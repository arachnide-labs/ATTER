"""Cross every zone of the arena with every driving mode and report what works.

Usage: python scripts/run_arena.py [v1]

The robot starts on flat ground before a zone and drives across it. Like a person at
the keyboard, the driver holds W and taps Q or E to stay on the centre line. Where the feet land relative to an obstacle matters, so each crossing is
tried from TRIES starting points spread over one stride.

  crossed  tries in which all feet left the zone at the far end without a fall
  peak     highest joint torque of all tries, in N m
  torque   whether every try kept the torque limit of the mode on flat ground, or the
           bump criterion of acceptance.py for the rough gait on a bump

The red zone shows the limit of v1. It is not something the robot has to manage, so
it does not count for the exit code, which is 1 if no mode crosses a zone every time.
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from acceptance import torque_ok
from atter.gait import GaitError
from atter.teleop import command_from_keys
from walk import GAITS, load, walk

MODES = {"trot": "normal", "slow": "slow", "terrain": "terrain (G)", "rough": "rough (Shift)"}
TRIES = 3
CLEARANCE = 0.20  # m, body centre to the edge of the zone at the start and at the end
STEER_AT = math.radians(6)  # heading error at which the driver starts to steer
PATIENCE = 1.8  # times the planned duration before a try counts as stuck


def zones(model):
    """Name: (first x, last x, centre y, half width) of every zone."""
    sites = [model.site(i) for i in range(model.nsite)]
    return {
        s.name.removeprefix("zone_"): (s.pos[0] - s.size[0], s.pos[0] + s.size[0], s.pos[1], s.size[1])
        for s in sites if s.name.startswith("zone_")
    }


def cross(job):
    """Return how a try ended, the peak torque, the largest tilt and the torque verdict."""
    version, name, mode, attempt = job
    config, model = load(version, "arena")
    first, last, y, half_width = zones(model)[name]
    speed = config[GAITS[mode]]["speed"]
    if mode == "rough":
        g = {**config["gait"], **config["rough_gait"]}
        stride = speed * 4 * (g["shift_time"] + g["swing_time"])
    else:
        stride = speed * config["terrain_gait" if mode == "terrain" else "trot_gait"]["period"]
    start = first - CLEARANCE - stride * attempt / TRIES
    goal = last + CLEARANCE

    def done(data):
        return data.qpos[0] >= goal or abs(data.qpos[1] - y) > half_width

    end = {}
    held = {"W", "SHIFT"} if mode == "rough" else {"W"}
    steering = set()

    def watch(data):
        end["position"] = data.qpos[:2].copy()
        rotation = data.body("base").xmat
        # Aim at the centre line half a metre ahead.
        error = math.atan2(rotation[3], rotation[0]) + math.atan2(data.qpos[1] - y, 0.5)
        steering.clear()
        if abs(error) > STEER_AT:
            steering.add("E" if error > 0 else "Q")
        return done(data)

    def command(_):
        return command_from_keys(held | steering, config, mode if mode in ("slow", "terrain") else "normal")[0]

    try:
        result = walk(config, model, command, PATIENCE * (goal - start) / speed, mode,
                      start=(start, y), done=watch)
    except GaitError as error:
        return f"rejected: {error}", math.nan, math.nan, False
    x, sideways = end["position"][0], abs(end["position"][1] - y)
    if result.fell:
        outcome = f"fell at {x - first:+.2f} m"
    elif sideways > half_width:
        outcome = f"left the zone sideways at {x - first:+.2f} m"
    elif x < goal - 0.005:
        outcome = f"stuck at {x - first:+.2f} m"
    else:
        outcome = "crossed"
    budget = config["servo"]["stall_torque"] / 2
    scene = "bump" if name.startswith("bump") and mode == "rough" else "scene"
    return outcome, result.torque.max(), result.tilt, torque_ok(scene, mode, result, budget)


def main(version="v1"):
    _, model = load(version, "arena")
    names = list(zones(model))
    jobs = [(version, name, mode, i) for mode in reversed(MODES) for name in names for i in range(TRIES)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = dict(zip(jobs, pool.map(cross, jobs)))
    print(f"{'zone':<18} {'mode':<14} crossed  peak   tilt  torque")
    passed = True
    for name in names:
        works = False
        for mode, label in MODES.items():
            tries = [results[version, name, mode, i] for i in range(TRIES)]
            crossed = sum(outcome == "crossed" for outcome, *_ in tries)
            works |= crossed == TRIES
            reasons = sorted({outcome for outcome, *_ in tries} - {"crossed"})
            print(f"{name:<18} {label:<14} {crossed}/{TRIES}      {np.nanmax([t[1] for t in tries]):.3f}  "
                  f"{np.nanmax([t[2] for t in tries]):4.1f}  {'ok  ' if all(t[3] for t in tries) else 'OVER'}  "
                  + "; ".join(reasons))
        if not name.startswith("limit"):
            passed &= works
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:2]))
