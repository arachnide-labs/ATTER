"""Walk ATTER with one of its gaits and report distance, tilt and peak torque.

Usage:
  python scripts/walk.py forward               # watch one direction in the viewer
  python scripts/walk.py all --headless        # measure every direction, no window
  python scripts/walk.py left --speed 0.01 --duration 60
  python scripts/walk.py forward --scene slope --rough --duration 70
"""
import argparse
import contextlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import yaml

from atter.gait import CrawlGait, GaitError
from atter.kinematics import JOINTS
from atter.trot import TrotGait

ROOT = Path(__file__).resolve().parents[1]
# Unit command (vx, vy, yaw rate): forward is +x, left is +y, yaw is counter-clockwise.
DIRECTIONS = {
    "forward": (1, 0, 0),
    "backward": (-1, 0, 0),
    "left": (0, 1, 0),
    "right": (0, -1, 0),
    "turn-left": (0, 0, 1),
    "turn-right": (0, 0, -1),
}
SCENES = ("scene", "slope", "bump", "arena")
# Gait names and the config section with their default speed.
GAITS = {"trot": "trot_gait", "slow": "slow_gait", "terrain": "terrain_gait", "crawl": "gait", "rough": "rough_gait"}
SETTLE_TIME = 0.5  # s, stand still before the first step
FALL_TILT = 30  # deg


@dataclass
class Result:
    planned: np.ndarray  # x, y (m) and yaw (rad) the gait asked for
    moved: np.ndarray  # x, y (m) and yaw (rad) the body reached
    tilt: float  # deg, largest angle between body z and vertical
    # Per joint, shape (legs, 3):
    torque: np.ndarray  # N m, peak
    rms: np.ndarray  # N m
    average: np.ndarray  # N m, highest moving average
    stall_run: np.ndarray  # s, longest unbroken time at the stall torque
    available: float  # N m, stall torque of the servos in this run
    fell: bool


def load(version="v1", scene="scene"):
    folder = ROOT / "robots" / version
    config = yaml.safe_load((folder / "config.yaml").read_text())
    return config, mujoco.MjModel.from_xml_path(str(folder / "mjcf" / f"{scene}.xml"))


def command_for(direction, speed, turn_rate):
    return np.array(DIRECTIONS[direction]) * [speed, speed, turn_rate]


def imu_up(data):
    """Direction opposite to gravity in the body frame, from the IMU attitude."""
    w, x, y, z = data.sensor("imu_quat").data
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def longest_run(flags):
    """Length of the longest unbroken run of True in each column."""
    longest = current = np.zeros(flags.shape[1], dtype=int)
    for row in flags:
        current = (current + 1) * row
        longest = np.maximum(longest, current)
    return longest


def highest_average(values, samples):
    """Highest mean over a window of samples, for each column."""
    total = np.cumsum(np.vstack([np.zeros(values.shape[1]), values]), axis=0)
    samples = min(samples, len(values))
    return (total[samples:] - total[:-samples]).max(axis=0) / samples


def make_gait(config, dt, mode):
    if mode in ("trot", "slow", "terrain"):  # trot and slow differ only in speed
        return TrotGait(config, dt, terrain=mode == "terrain")
    return CrawlGait(config, dt, rough=mode == "rough")


class ServoLink:
    """Commands to the servos at a limited rate.

    The gait is sampled once per period. The servos hold each target for a whole period
    and receive it one period after it was sampled.
    """

    def __init__(self, angles, rate, dt):
        self.samples = round(1 / (rate * dt))
        if self.samples < 1 or abs(self.samples * rate * dt - 1) > 1e-6:
            raise ValueError(f"{rate} Hz is not a whole number of {dt} s samples")
        self.held = self.waiting = np.array(angles)
        self.count = 0

    def __call__(self, target):
        if self.count % self.samples == 0:
            self.held, self.waiting = self.waiting, np.array(target)
        self.count += 1
        return self.held


def walk(config, model, command, duration, mode="crawl", viewer=None, data=None, imu_noise=0.0,
         start=(0.0, 0.0), done=None, servo_rate=None):
    """Follow a command for duration seconds with a gait from GAITS.

    command is (vx, vy, yaw rate) or a function of time that returns it.

    imu_noise is the standard deviation of the measured tilt in degrees, drawn
    anew for every sample. start is where the robot stands first, on flat ground.
    done(data) ends the walk early when it returns True. servo_rate is the rate in Hz of
    the commands to the servos, see ServoLink; the default is the rate in the config, and 0 lets the servos
    follow every sample at once. Raises GaitError if the gait
    rejects a step.
    """
    data = data or mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[:2] = start
    gait = make_gait(config, model.opt.timestep, mode)
    actuators = [model.actuator(f"{leg}_{joint}").id for leg in config["legs"] for joint in JOINTS]
    if servo_rate is None:
        servo_rate = config["servo"]["command_rate"]
    link = ServoLink(gait.angles, servo_rate, model.opt.timestep) if servo_rate else np.asarray
    base = data.body("base")
    efforts = []  # absolute torque of every joint at every sample
    tilt = yaw = 0.0
    heading = 0.0

    def advance(target):
        nonlocal tilt, yaw, heading
        started = time.perf_counter()
        data.ctrl[actuators] = link(target)
        mujoco.mj_step(model, data)
        rotation = base.xmat.reshape(3, 3)
        tilt = max(tilt, math.degrees(math.acos(np.clip(rotation[2, 2], -1, 1))))
        efforts.append(np.abs(data.actuator_force[actuators]))
        measured = math.atan2(rotation[1, 0], rotation[0, 0])
        yaw += math.remainder(measured - heading, math.tau)  # keep counting past 180 deg
        heading = measured
        if viewer:
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.perf_counter() - started)))
        return tilt < FALL_TILT and (viewer is None or viewer.is_running())

    noise = np.random.default_rng(0)

    running = all(advance(gait.angles) for _ in range(round(SETTLE_TIME / model.opt.timestep)))
    before = np.array([*base.xpos[:2], yaw])
    for sample in range(math.ceil(duration / model.opt.timestep)):
        if not running or (done and done(data)):
            break
        wanted = command(sample * model.opt.timestep) if callable(command) else command
        running = advance(gait.update(wanted, imu_up(data) + noise.normal(0, math.radians(imu_noise), 3)))
    moved = np.array([*base.xpos[:2], yaw]) - before
    efforts = np.array(efforts)
    available = float(model.actuator_forcerange[actuators, 1].min())
    window = round(config["torque_limits"]["average_time"] / model.opt.timestep)
    per_joint = [
        efforts.max(axis=0),
        np.sqrt((efforts**2).mean(axis=0)),
        highest_average(efforts, window),
        longest_run(efforts >= 0.999 * available) * model.opt.timestep,
    ]
    per_joint = [values.reshape(-1, len(JOINTS)) for values in per_joint]
    return Result(gait.body.copy(), moved, tilt, *per_joint, available, tilt >= FALL_TILT)


def load_limits(config, mode, available):
    """Limits of the RMS and the moving average for a gait from GAITS, as shares of the
    available torque (N m). Servos that a test has weakened have limits of their own."""
    limits = config["torque_limits"]
    if available < 0.999 * config["servo"]["stall_torque"]:
        return limits["weak_servo"]["rms"], limits["weak_servo"]["average"]
    return limits["rms"], limits["average"][mode]


def torque_ok(config, mode, result):
    """Whether every joint keeps the torque_limits of the config for a gait from GAITS."""
    rms, average = load_limits(config, mode, result.available)
    return bool(
        result.rms.max() <= rms * result.available
        and result.average.max() <= average * result.available
        and result.stall_run.max() <= config["torque_limits"]["stall_time"] + 1e-9
    )


def set_servos(model, config, kp, torque):
    """Give all servos another gain (N m/rad) and a share of the stall torque.

    kv follows kp, so that the damping ratio stays as with the gains in the config.
    """
    servo = config["servo"]
    # The joint damping models the back-EMF and adds to kv.
    back_emf = servo["stall_torque"] / servo["no_load_speed"]
    kv = (servo["kv"] + back_emf) * math.sqrt(kp / servo["kp"]) - back_emf
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 2] = -kv
    model.actuator_forcerange[:] = np.array([-1, 1]) * servo["stall_torque"] * torque


def report(name, result, config, mode):
    x, y, yaw = result.moved * [1000, 1000, math.degrees(1)]
    px, py, pyaw = result.planned * [1000, 1000, math.degrees(1)]
    rms, average = load_limits(config, mode, result.available)
    print(f"\n{name}{': FELL' if result.fell else ''}")
    print(f"  moved     x {x:+.0f} mm, y {y:+.0f} mm, yaw {yaw:+.1f} deg")
    print(f"  planned   x {px:+.0f} mm, y {py:+.0f} mm, yaw {pyaw:+.1f} deg")
    print(f"  max tilt  {result.tilt:.2f} deg")
    print(f"  load      RMS {result.rms.max() / result.available:.0%} (limit {rms:.0%}), "
          f"average {result.average.max() / result.available:.0%} (limit {average:.0%}), "
          f"at stall {result.stall_run.max():.3f} s in a row (limit {config['torque_limits']['stall_time']} s): "
          f"{'pass' if torque_ok(config, mode, result) else 'FAIL'}")
    print(f"  peak torque in N m (stall {result.available:.3f})")
    for leg, row in enumerate(result.torque, start=1):
        print(f"    L{leg}  " + "   ".join(f"{joint} {torque:.3f}" for joint, torque in zip(JOINTS, row)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("direction", nargs="?", default="forward", choices=[*DIRECTIONS, "all"])
    parser.add_argument("--speed", type=float, help="m/s (default from config.yaml)")
    parser.add_argument("--turn-rate", type=float, help="rad/s (default from config.yaml)")
    parser.add_argument("--duration", type=float, default=20, help="s per direction (default %(default)s)")
    parser.add_argument("--headless", action="store_true", help="run without a viewer, faster than real time")
    parser.add_argument("--scene", default="scene", choices=SCENES)
    parser.add_argument("--gait", default="trot", choices=GAITS, help="trot, slow for a slower trot, terrain for high steps, rough for slopes "
                        "and bumps, crawl for one leg at a time (default %(default)s)")
    parser.add_argument("--rough", dest="gait", action="store_const", const="rough", help="short for --gait rough")
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()

    config, model = load(args.version, args.scene)
    defaults = config[GAITS[args.gait]]
    speed = args.speed if args.speed is not None else defaults["speed"]
    turn_rate = args.turn_rate if args.turn_rate is not None else defaults["turn_rate"]
    data = mujoco.MjData(model)
    if args.gait in ("trot", "terrain"):
        print("Simulation only: this gait is not tested on real servos")
    names = list(DIRECTIONS) if args.direction == "all" else [args.direction]
    failed = False
    opened = contextlib.nullcontext() if args.headless else mujoco.viewer.launch_passive(model, data)
    with opened as viewer:
        if viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("base").id
        for name in names:
            if viewer and not viewer.is_running():
                break
            try:
                result = walk(config, model, command_for(name, speed, turn_rate),
                              args.duration, args.gait, viewer, data)
            except GaitError as error:
                print(f"\n{name}: {error}")
                failed = True
                continue
            report(name, result, config, args.gait)
            failed |= result.fell
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
