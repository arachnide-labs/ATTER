# ATTER

A quadruped spider robot, designed in Fusion and simulated in MuJoCo. Named after "attercop", an old English word for spider.

![ATTER v1 standing in MuJoCo](robots/v1/docs/stand.png)

**Status:** v1.0.0 is in simulation. It trots on flat ground at a command of 12.6 cm/s, which gives a real speed of 11.9 cm/s at kp 5 and 100% torque (simulation only until the servos are tested), or at a command of 8 cm/s in slow mode, climbs a 10 degree slope and crosses a 15 mm bump, although the bump overloads the servos briefly; no physical robot has been built. Commands of 13 cm/s and more fail the tests: the switch to terrain mode takes too long, and from 13.5 cm/s mode switches also break the torque criterion.

| | v1 |
|---|---|
| Joints | 12 (4 legs, 3 each) |
| Servo | MG90S |
| Standing size | 203 × 203 × 85 mm |
| Mass | about 436 g (CAD plus estimated electronics) |
| Controller | ESP32 |

## Quick start

```bash
pip install -e ".[dev]"
python scripts/view.py     # open the MuJoCo viewer
python scripts/walk.py     # trot forward; --help lists directions and gaits
python scripts/teleop.py   # drive with the keyboard; T slow, G terrain, J jump, W/A/S/D + J dash (simulation only), hold Shift for rough
python scripts/teleop.py --scene arena  # bumps, hills, rough and slippery ground
python scripts/run_arena.py             # try every arena zone in every mode
python scripts/jump_test.py             # measure the jump and the dash with weaker and softer servos
pytest                     # check the model
```

## Layout

```text
src/atter/        shared control code
scripts/          model generator and viewer
tests/            model checks
robots/v1/        config, CAD, MJCF and spec for version 1
```

`robots/v1/config.yaml` is the source of truth for the simulated robot. After editing it, run `python scripts/build_mjcf.py`. The arena comes from `python scripts/build_arena.py`.

The full design specification is in [robots/v1/docs/spec.md](robots/v1/docs/spec.md) (in Indonesian).

## License

Apache License 2.0. See [LICENSE](LICENSE).
