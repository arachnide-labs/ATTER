"""Run the acceptance tests for the crawl gait and print a report.

Usage: python scripts/acceptance.py [v1]

Exits with 1 if a run misses its goal or a joint breaks the torque criterion:
  - flat ground and slope: peak torque stays within half of stall;
  - bump: short peaks are accepted, see BUMP_* below.
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

from atter.gait import GaitError
from walk import command_for, load, report, walk

SPEED = {False: 0.02, True: 0.01}  # m/s, by rough mode
TURN_RATE = 0.2  # rad/s
# name: scene, direction, duration (s), goal along the direction (m or rad)
# The slope and bump scenes use the rough gait.
# On the slope and the bump the goal puts all four feet well past the obstacle's
# first edge: 0.5 m up the slope, and 0.1 m clear of the bump.
RUNS = {
    "forward 2 m": ("scene", "forward", 106, 2.0),
    "backward 2 m": ("scene", "backward", 106, 2.0),
    "left 2 m": ("scene", "left", 106, 2.0),
    "right 2 m": ("scene", "right", 106, 2.0),
    "turn 360 deg": ("scene", "turn-left", 36, math.tau),
    "slope 10 deg": ("slope", "forward", 80, 0.7),
}
# Where the feet land relative to the bump decides how hard it is, so the bump is
# moved in quarters of the 32 mm stride.
BUMP_SHIFTS = (0, 0.008, 0.016, 0.024)
RUNS |= {f"bump +{shift * 1000:.0f} mm": ("bump", "forward", 60, 0.5 + shift) for shift in BUMP_SHIFTS}
# Torque criterion for the bump only, for every joint.
BUMP_MAX_OVER_BUDGET = 0.3  # s without a break above half of stall
BUMP_MAX_AT_STALL = 0.05  # s in total at the stall limit
# The RMS torque must also stay below half of stall.


def torque_ok(scene, result, budget):
    if scene == "bump":
        return bool(
            result.over_budget.max() <= BUMP_MAX_OVER_BUDGET
            and result.at_stall.max() <= BUMP_MAX_AT_STALL
            and result.rms.max() < budget
        )
    return bool(result.torque.max() <= budget)


def run(name, version):
    scene, direction, duration, goal = RUNS[name]
    config, model = load(version, scene)
    rough = scene != "scene"
    if scene == "bump":
        model.geom("bump").pos[0] += goal - 0.5
    try:
        return walk(config, model, command_for(direction, SPEED[rough], TURN_RATE), duration, rough)
    except GaitError as error:
        return error


def main(version="v1"):
    config, _ = load(version)
    budget = config["servo"]["stall_torque"] / 2
    summary = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, result in zip(RUNS, pool.map(run, RUNS, [version] * len(RUNS))):
            scene, direction, _, goal = RUNS[name]
            if isinstance(result, GaitError):
                print(f"\n{name}: {result}")
                summary.append((name, False, False))
                continue
            report(name, result, budget)
            if scene == "bump":
                print(f"  worst joint: {result.over_budget.max():.3f} s in a row over budget, "
                      f"{result.at_stall.max():.3f} s at stall, RMS {result.rms.max():.3f} N m")
            progress = result.moved @ command_for(direction, 1, 1)
            reached = not result.fell and progress >= goal
            summary.append((name, reached, torque_ok(scene, result, budget)))
    print(f"\n{'run':<14} goal  torque")
    for name, reached, light in summary:
        print(f"{name:<14} {'pass' if reached else 'FAIL'}  {'pass' if light else 'FAIL'}")
    return int(not all(reached and light for _, reached, light in summary))


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:2]))
