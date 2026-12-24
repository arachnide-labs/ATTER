"""Test every driving mode with slower servo commands and weaker or softer servos.

Usage: python scripts/servo_test.py [--modes normal slow terrain rough] [--rates 50 100 250] [--csv FILE]

The gaits, speeds and limits stay as they are; only the servos change:

  rate    commands per second. A target is held between two commands and arrives one
          period late.
  kp      position gain in N m/rad. kv follows it, so that the damping ratio stays the
          same as with the gains in config.yaml.
  torque  share of the stall torque in config.yaml. The limits are shares of what is left,
          and below 100% the weak_servo limits apply.

A mode passes when, in all its runs, the robot does not fall, gets far enough and keeps
the torque_limits of the config. It is reliable when it passes with every gain at 80 and
100% torque; 60% is reported only. The peak is no criterion. An asterisk marks a row in
which only kp decides between pass and fail.
"""
import argparse
import csv
import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from atter.gait import GaitError
from walk import GAITS, load, set_servos, torque_ok, walk

KPS = (2, 3, 5)
TORQUES = (0.6, 0.8, 1.0)
RELIABLE_FROM = 0.8  # share of the stall torque
MODES = {"normal": "trot", "slow": "slow", "terrain": "terrain", "rough": "rough"}
MIN_PROGRESS = 0.7  # of the planned motion; the feet slip up to 13% even with ideal servos
SWITCH_TIME = 1.13  # s between sudden changes, not a multiple of a step
# name: scene, unit command or two alternating ones, duration (s), distance to reach (m)
TROT_RUNS = {
    "forward": ("scene", [(1, 0, 0)], 6, None),
    "diagonal": ("scene", [(0.5, 0.5, 0)], 6, None),
    "turn": ("scene", [(0, 0, 1)], 5, None),
    "reverse": ("scene", [(1, 0, 0), (-1, 0, 0)], 7, None),
}
ROUGH_RUNS = {
    "forward": ("scene", [(1, 0, 0)], 16, None),
    "slope": ("slope", [(1, 0, 0)], 80, 0.7),
    "bump": ("bump", [(1, 0, 0)], 60, 0.5),
}


def try_run(job):
    """Return the numbers of one run."""
    mode, name, rate, kp, torque = job
    scene, units, duration, goal = (ROUGH_RUNS if mode == "rough" else TROT_RUNS)[name]
    config, model = load("v1", scene)
    set_servos(model, config, kp, torque)
    g = config[GAITS[MODES[mode]]]
    commands = np.array(units) * [g["speed"], g["speed"], g["turn_rate"]]
    try:
        result = walk(
            config, model, lambda t: commands[int(t / SWITCH_TIME) % len(commands)], duration, MODES[mode],
            done=goal and (lambda data: data.qpos[0] >= goal), servo_rate=rate,
        )
    except GaitError:
        return dict(peak=math.nan, rms=math.nan, average=math.nan, stall=math.nan, tilt=math.nan, progress=0.0,
                    fell=False, rejected=True, torque_ok=False, arrived=False)
    if goal:
        progress = result.moved[0] / goal
        arrived = progress > 0.98
    elif len(commands) > 1:
        progress, arrived = 1.0, True  # comes back to the start
    else:
        progress = result.moved @ commands[0] / (result.planned @ commands[0])
        arrived = progress >= MIN_PROGRESS
    return dict(
        peak=result.torque.max(), rms=result.rms.max() / result.available,
        average=result.average.max() / result.available, stall=result.stall_run.max(), tilt=result.tilt,
        progress=progress if arrived else min(progress, 0.99), fell=result.fell, rejected=False,
        torque_ok=torque_ok(config, MODES[mode], result), arrived=arrived,
    )


def summarise(runs):
    """Worst values over the runs of one mode, and why it fails."""
    reasons = []
    for name, r in runs.items():
        if r["fell"]:
            reasons.append(f"{name} fell")
        elif r["rejected"]:
            reasons.append(f"{name} rejected")
        else:
            reasons += [f"{name} too short"] * (not r["arrived"]) + [f"{name} torque"] * (not r["torque_ok"])
    worst = {key: float(np.nanmax([r[key] for r in runs.values()])) for key in ("peak", "rms", "average", "stall", "tilt")}
    return worst | {
        "progress": min(r["progress"] for r in runs.values()),
        "fell": any(r["fell"] for r in runs.values()), "passed": not reasons, "reasons": "; ".join(reasons),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--rates", nargs="+", type=int, help="Hz (default from config.yaml)")
    parser.add_argument("--csv", help="also write all numbers to this file")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    servo = load()[0]["servo"]
    rates = args.rates or [servo["command_rate"]]
    # The first setting has ideal servos that follow every sample at once.
    settings = [(0, servo["kp"], 1.0), *itertools.product(rates, KPS, TORQUES)]
    jobs = [
        (mode, name, *setting) for mode in args.modes for setting in settings
        for name in (ROUGH_RUNS if mode == "rough" else TROT_RUNS)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(jobs, pool.map(try_run, jobs)))
    rows = []
    for mode in args.modes:
        for setting in settings:
            runs = {job[1]: r for job, r in results.items() if job[0] == mode and job[2:] == setting}
            rate, kp, torque = setting
            rows.append({"mode": mode, "rate": rate or "ideal", "torque": torque, "kp": kp, **summarise(runs)})
    order = {"ideal": 0, **{rate: rate for rate in rates}}
    rows.sort(key=lambda r: (args.modes.index(r["mode"]), order[r["rate"]], r["torque"], r["kp"]))
    for row in rows:
        same = [r["passed"] for r in rows if all(r[k] == row[k] for k in ("mode", "rate", "torque"))]
        row["kp_decides"] = len(set(same)) > 1
    print(f"{'mode':<8} rate  torque kp   peak   rms  average  stall  tilt  way   result")
    for r in rows:
        verdict = ("pass" if r["passed"] else "FAIL") + ("*" if r["kp_decides"] else "")
        print(f"{r['mode']:<8} {r['rate']:<5} {r['torque']:4.0%}   {r['kp']:g}   {r['peak']:.3f}  {r['rms']:4.0%}  "
              f"{r['average']:5.0%}   {r['stall']:.3f}  {r['tilt']:4.1f}  {r['progress']:4.0%}  {verdict:<6} {r['reasons']}")
    print()
    for mode, rate in itertools.product(args.modes, rates):
        needed = [r for r in rows if (r["mode"], r["rate"]) == (mode, rate) and r["torque"] >= RELIABLE_FROM]
        passed = sum(r["passed"] for r in needed)
        print(f"{mode:<8} {rate} Hz: {'reliable' if passed == len(needed) else 'NOT reliable'} "
              f"({passed} of {len(needed)} at {RELIABLE_FROM:.0%} torque and more)")
    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
