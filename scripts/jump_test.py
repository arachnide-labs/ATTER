"""Test the jump on the spot and the dash with weaker and softer servos.

Usage: python scripts/jump_test.py [--jumps 5] [--directions jump W A S D]

SIMULATION ONLY. The robot jumps several times in a row through the teleop, with the
servo commands held and one period late. Every row shows the worst of these jumps:

  far      mm, how far a dash gets
  lift     mm, how high the lowest foot gets above the floor
  landing  highest total force of the floor after the flight, in robot weights
  stall    s, longest unbroken time of a joint at the stall torque
  tilt     deg, turn in deg
  slide    mm, away from the start for a jump and sideways for a dash
  floor    parts other than the feet that touch the floor

The landing force depends on how soft the floor of the simulation is. Use it to compare
jumps, not to predict the force on a real floor.

A direction passes when all rows at 80 and 100% torque pass; 60% is reported only. The
sequence does not use the IMU: noise can only change whether a jump may start.
"""
import argparse
import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from atter.kinematics import JOINTS
from atter.teleop import DASHES, JUMP, Teleop
from walk import FALL_TILT, SETTLE_TIME, ServoLink, imu_up, load, set_servos

NAMES = {"": "jump", "W": "forward", "S": "backward", "A": "left", "D": "right"}
KPS = (2, 3, 5)
TORQUES = (0.6, 0.8, 1.0)
REPORTED_ONLY = 0.6  # share of the stall torque
MAX_LANDING = 4  # robot weights
# Standing still after a jump:
MAX_SPEED = 0.01  # m/s, of the body
MAX_SINK = 3  # mm, change of the body height
AIRBORNE = 0.0015  # m, all feet above this: the flight has begun
# Requirements in mm and deg; pairs are for 100% torque and for less.
JUMP_LIMITS = {"far": (0, 0), "lift": (25, 20), "tilt": 5, "slide": 10, "turn": math.inf}
DASH_LIMITS = {"far": (60, 50), "lift": (12, 8), "tilt": 8, "slide": 10, "turn": 3}


def measure(config, model, jumps=5, imu_noise=0.0, key=""):
    """Jump several times and return the measured values of every jump. key is the
    movement key held for a dash, or empty for a jump on the spot."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    dt = model.opt.timestep
    teleop = Teleop(config, dt)
    link = ServoLink(teleop.gait.angles, config["servo"]["command_rate"], dt)
    actuators = [model.actuator(f"{leg}_{joint}").id for leg in config["legs"] for joint in JOINTS]
    feet = [model.geom(f"{leg}_foot").id for leg in config["legs"]]
    radius = config["geometry"]["foot_radius"]
    floor = model.geom("floor").id
    stall = 0.999 * model.actuator_forcerange[actuators, 1]
    weight = model.body("base").subtreemass[0] * -model.opt.gravity[2]
    noise = np.random.default_rng(0)
    base = data.body("base")

    def step():
        up = imu_up(data) + noise.normal(0, math.radians(imu_noise), 3)
        data.ctrl[actuators] = link(teleop.update(up))
        mujoco.mj_step(model, data)
        return math.degrees(math.acos(np.clip(base.xmat[8], -1, 1)))

    def heading():
        return math.atan2(base.xmat[3], base.xmat[0])

    for _ in range(round(SETTLE_TIME / dt)):
        step()
    height = data.qpos[2]
    results = []
    for _ in range(jumps):
        if key:
            teleop.press(key)
        teleop.press(JUMP)
        start, yaw = data.qpos[:2].copy(), heading()
        lift = landing = tilt = slide = turn = 0.0
        run, longest = np.zeros(len(actuators), dtype=int), 0
        airborne = False
        touching = set()
        while True:
            tilt = max(tilt, step())
            lowest = data.geom_xpos[feet, 2].min() - radius
            lift = max(lift, lowest)
            airborne |= lowest > AIRBORNE
            if airborne:  # the floor pushes the free joint of the body up
                landing = max(landing, data.qfrc_constraint[2] / weight)
            run = (run + 1) * (np.abs(data.actuator_force[actuators]) >= stall)
            longest = max(longest, run.max())
            moved = data.qpos[:2] - start
            far = 0.0
            if key:  # along and across the dash
                x, y = DASHES[key]
                c, s = math.cos(yaw), math.sin(yaw)
                along = np.array([c * x - s * y, s * x + c * y])
                far, moved = moved @ along, moved - (moved @ along) * along
            slide = max(slide, math.hypot(*moved))
            turn = max(turn, abs(math.degrees(math.remainder(heading() - yaw, math.tau))))
            touching |= set(data.contact.geom.flat) - {floor, *feet}
            if teleop.jump is None or tilt >= FALL_TILT:
                break
        teleop.release_all()
        results.append(dict(
            far=far * 1000, lift=lift * 1000, landing=landing, stall=longest * dt, tilt=tilt,
            slide=slide * 1000, turn=turn, floor=len(touching), refused=teleop.notice, fell=tilt >= FALL_TILT,
            speed=float(np.linalg.norm(data.qvel[:3])), sink=abs(data.qpos[2] - height) * 1000,
        ))
        if results[-1]["fell"]:
            break
        while teleop.pause:
            step()
    return results


def problems(config, results, torque, key=""):
    """What breaks a requirement, as a list of names."""
    weak = torque < 0.999
    limits = DASH_LIMITS if key else JUMP_LIMITS
    stall = config["dash" if key else "jump"]["weak_stall_time" if weak else "stall_time"]
    checks = {
        "refused": any(r["refused"] for r in results),
        "fell": any(r["fell"] for r in results),
        "far": min(r["far"] for r in results) < limits["far"][weak],
        "lift": min(r["lift"] for r in results) < limits["lift"][weak],
        "landing": max(r["landing"] for r in results) > MAX_LANDING,
        "stall": max(r["stall"] for r in results) > stall + 1e-9,
        "tilt": max(r["tilt"] for r in results) > limits["tilt"],
        "slide": max(r["slide"] for r in results) > limits["slide"],
        "turn": max(r["turn"] for r in results) > limits["turn"],
        "floor": any(r["floor"] for r in results),
        "not stable": any(r["speed"] > MAX_SPEED or r["sink"] > MAX_SINK for r in results),
    }
    return [name for name, broken in checks.items() if broken]


def try_servos(job):
    key, torque, kp, noise, jumps = job
    config, model = load()
    set_servos(model, config, kp, torque)
    results = measure(config, model, jumps, noise, key)
    return results, problems(config, results, torque, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jumps", type=int, default=5, help="jumps in a row (default %(default)s)")
    parser.add_argument("--directions", nargs="+", default=["jump", *DASHES], choices=["jump", *DASHES])
    parser.add_argument("--noise", type=float, default=0.1, help="IMU noise in deg (default %(default)s)")
    args = parser.parse_args()
    keys = [name.replace("jump", "") for name in args.directions]
    jobs = [(*job, args.noise, args.jumps) for job in itertools.product(keys, TORQUES, KPS)]
    print("Simulation only: the jump and the dash are not tested on real servos\n")
    print("direction  torque  kp  jumps    far   lift  landing  stall  tilt  turn  slide  floor  result")
    failed = False
    with ProcessPoolExecutor(max_workers=6) as pool:
        for (key, torque, kp, *_), (results, broken) in zip(jobs, pool.map(try_servos, jobs)):
            def worst(name):
                return max(r[name] for r in results)

            reported_only = torque <= REPORTED_ONLY
            failed |= bool(broken) and not reported_only
            print(f"{NAMES[key]:<9}  {torque:5.0%}   {kp}   {len(results):>3}    {min(r['far'] for r in results):5.1f}  "
                  f"{min(r['lift'] for r in results):5.1f}   {worst('landing'):5.2f}   {worst('stall'):.3f}  "
                  f"{worst('tilt'):4.1f}  {worst('turn'):4.1f}  {worst('slide'):5.1f}  {worst('floor'):>3}    "
                  f"{'FAIL ' + ', '.join(broken) if broken else 'pass'}{' (reported only)' if reported_only else ''}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
