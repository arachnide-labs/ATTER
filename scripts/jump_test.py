"""Test the jump on the spot with weaker and softer servos.

Usage: python scripts/jump_test.py [--jumps 5]

SIMULATION ONLY. The robot jumps several times in a row through the teleop, with the
servo commands held and one period late. Every row shows the worst of these jumps:

  lift     mm, how high the lowest foot gets above the floor
  landing  highest total force of the floor after the flight, in robot weights
  stall    s, longest unbroken time of a joint at the stall torque
  tilt     deg, slide in mm: largest values of a jump
  floor    parts other than the feet that touch the floor

The landing force depends on how soft the floor of the simulation is. Use it to compare
jumps, not to predict the force on a real floor.

The jump passes when all rows at 80 and 100% torque pass; 60% is reported only. The
sequence does not use the IMU: noise can only change whether a jump may start.
"""
import argparse
import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from atter.kinematics import JOINTS
from atter.teleop import JUMP, Teleop
from walk import FALL_TILT, SETTLE_TIME, ServoLink, imu_up, load, set_servos

KPS = (2, 3, 5)
TORQUES = (0.6, 0.8, 1.0)
NOISES = (0, 0.1)  # deg
REPORTED_ONLY = 0.6  # share of the stall torque
MIN_LIFT, MIN_LIFT_WEAK = 25, 20  # mm
MAX_LANDING = 4  # robot weights
MAX_TILT = 5  # deg
MAX_SLIDE = 10  # mm
# Standing still after a jump:
MAX_SPEED = 0.01  # m/s, of the body
MAX_SINK = 3  # mm, change of the body height
AIRBORNE = 0.0015  # m, all feet above this: the flight has begun


def measure(config, model, jumps=5, imu_noise=0.0):
    """Jump several times and return the measured values of every jump."""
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

    def step():
        up = imu_up(data) + noise.normal(0, math.radians(imu_noise), 3)
        data.ctrl[actuators] = link(teleop.update(up))
        mujoco.mj_step(model, data)
        return math.degrees(math.acos(np.clip(data.body("base").xmat[8], -1, 1)))

    for _ in range(round(SETTLE_TIME / dt)):
        step()
    height = data.qpos[2]
    results = []
    for _ in range(jumps):
        teleop.press(JUMP)
        start = data.qpos[:2].copy()
        lift = landing = tilt = slide = 0.0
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
            slide = max(slide, math.dist(data.qpos[:2], start))
            touching |= set(data.contact.geom.flat) - {floor, *feet}
            if teleop.jump is None or tilt >= FALL_TILT:
                break
        results.append(dict(
            lift=lift * 1000, landing=landing, stall=longest * dt, tilt=tilt, slide=slide * 1000,
            floor=len(touching), refused=teleop.notice, fell=tilt >= FALL_TILT,
            speed=float(np.linalg.norm(data.qvel[:3])), sink=abs(data.qpos[2] - height) * 1000,
        ))
        if results[-1]["fell"]:
            break
        while teleop.pause:
            step()
    return results


def problems(config, results, torque):
    """What breaks a requirement, as a list of names."""
    weak = torque < 0.999
    stall = config["jump"]["weak_stall_time" if weak else "stall_time"]
    checks = {
        "refused": any(r["refused"] for r in results),
        "fell": any(r["fell"] for r in results),
        "lift": min(r["lift"] for r in results) < (MIN_LIFT_WEAK if weak else MIN_LIFT),
        "landing": max(r["landing"] for r in results) > MAX_LANDING,
        "stall": max(r["stall"] for r in results) > stall + 1e-9,
        "tilt": max(r["tilt"] for r in results) > MAX_TILT,
        "slide": max(r["slide"] for r in results) > MAX_SLIDE,
        "floor": any(r["floor"] for r in results),
        "not stable": any(r["speed"] > MAX_SPEED or r["sink"] > MAX_SINK for r in results),
    }
    return [name for name, broken in checks.items() if broken]


def try_servos(job):
    kp, torque, noise, jumps = job
    config, model = load()
    set_servos(model, config, kp, torque)
    results = measure(config, model, jumps, noise)
    return results, problems(config, results, torque)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jumps", type=int, default=5, help="jumps in a row (default %(default)s)")
    args = parser.parse_args()
    jobs = [(*job, args.jumps) for job in itertools.product(KPS, TORQUES, NOISES)]
    jobs.sort(key=lambda job: (job[1], job[0], job[2]))
    print("Simulation only: the jump is not tested on real servos\n")
    print("torque  kp  noise  jumps  lift  landing  stall  tilt  slide  floor  result")
    failed = False
    with ProcessPoolExecutor(max_workers=6) as pool:
        for (kp, torque, noise, _), (results, broken) in zip(jobs, pool.map(try_servos, jobs)):
            def worst(name):
                return max(r[name] for r in results)

            reported_only = torque <= REPORTED_ONLY
            failed |= bool(broken) and not reported_only
            print(f"{torque:5.0%}   {kp}   {noise:<4}   {len(results):>3}   {min(r['lift'] for r in results):5.1f}  "
                  f"{worst('landing'):5.2f}   {worst('stall'):.3f}  {worst('tilt'):4.1f}  {worst('slide'):4.1f}   "
                  f"{worst('floor'):>3}    {'FAIL ' + ', '.join(broken) if broken else 'pass'}"
                  f"{' (reported only)' if reported_only else ''}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
