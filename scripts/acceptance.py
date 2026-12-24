"""Run the acceptance tests for all gaits and print a report.

Usage: python scripts/acceptance.py [v1]

Exits with 1 if a run misses its goal or a joint breaks the torque_limits of the config.
The servos get their commands at the rate in the config.
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

from atter.gait import GaitError
from walk import GAITS, command_for, load, report, torque_ok, walk

# name: scene, gait, direction, duration (s), goal along the direction (m or rad)
# The speeds come from the config. The durations leave room for the feet that slide back:
# with 50 Hz servo commands the crawl and the rough gait lose 7 to 10% of the planned way.
# On the slope and the bump the goal puts all four feet well past the obstacle's
# first edge: 0.5 m up the slope, and 0.1 m clear of the bump.
RUNS = {
    f"{gait} {name}": ("scene", gait, direction, duration, goal)
    for gait, travel_time, turn_time in (("trot", 19, 10), ("slow", 28, 14), ("terrain", 25, 12), ("crawl", 118, 36))
    for name, direction, duration, goal in (  # feet slip a little, so turns take longer than planned
        ("forward 2 m", "forward", travel_time, 2.0),
        ("backward 2 m", "backward", travel_time, 2.0),
        ("left 2 m", "left", travel_time, 2.0),
        ("right 2 m", "right", travel_time, 2.0),
        ("turn 360 deg", "turn-left", turn_time, math.tau),
    )
}
RUNS["slope 10 deg"] = ("slope", "rough", "forward", 88, 0.7)
# Where the feet land relative to the bump decides how hard it is, so the bump is
# moved in quarters of the 32 mm stride.
BUMP_SHIFTS = (0, 0.008, 0.016, 0.024)
RUNS |= {f"bump +{shift * 1000:.0f} mm": ("bump", "rough", "forward", 60, 0.5 + shift) for shift in BUMP_SHIFTS}

def run(name, version):
    scene, gait, direction, duration, goal = RUNS[name]
    config, model = load(version, scene)
    speeds = config[GAITS[gait]]
    if scene == "bump":
        model.geom("bump").pos[0] += goal - 0.5
    try:
        return walk(config, model, command_for(direction, speeds["speed"], speeds["turn_rate"]), duration, gait)
    except GaitError as error:
        return error


def main(version="v1"):
    config, _ = load(version)
    summary = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name, result in zip(RUNS, pool.map(run, RUNS, [version] * len(RUNS))):
            _, gait, direction, _, goal = RUNS[name]
            if isinstance(result, GaitError):
                print(f"\n{name}: {result}")
                summary.append((name, False, False))
                continue
            report(name, result, config, gait)
            progress = result.moved @ command_for(direction, 1, 1)
            reached = not result.fell and progress >= goal
            summary.append((name, reached, torque_ok(config, gait, result)))
    print(f"\n{'run':<18} goal  torque")
    for name, reached, light in summary:
        print(f"{name:<18} {'pass' if reached else 'FAIL'}  {'pass' if light else 'FAIL'}")
    return int(not all(reached and light for _, reached, light in summary))


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:2]))
