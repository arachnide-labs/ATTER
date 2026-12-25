<div align="center">

# ATTER

A 3D-printable quadruped spider robot, designed in Fusion and simulated in MuJoCo.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MuJoCo 4.2+](https://img.shields.io/badge/MuJoCo-4.2%2B-6A3FB5)](https://mujoco.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE)

[Demo](#demo) •
[Specifications](#specifications) •
[Quick start](#quick-start) •
[Controls](#controls) •
[Results](#results) •
[Limitations](#limitations) •
[Repository layout](#repository-layout) •
[License](#license)

---

<img src="robots/v1/docs/stand.png" alt="ATTER v1 standing in MuJoCo" width="640">

*ATTER v1 standing in MuJoCo*

</div>

ATTER has four identical legs with three joints each, driven by MG90S servos. The name comes from "attercop", an old English word for spider. Version 1 exists only in simulation: it walks, jumps and dashes in MuJoCo, and no physical robot has been built.

## Demo

<div align="center">

<a href="robots/v1/docs/demo.mp4"><img src="robots/v1/docs/demo.jpg" alt="Play the demo video: ATTER crossing small blocks in the MuJoCo arena" width="640"></a>

*Click to play (36 s, simulation, not sped up): trot, small blocks, 10° hill, two dashes and a jump*

</div>

## Specifications

| | v1 |
|---|---|
| Joints | 12 (4 legs, 3 each) |
| Servo | MG90S |
| Standing size | 203 × 203 × 85 mm |
| Mass | about 436 g (CAD plus estimated electronics) |
| Controller | ESP32 (planned) |

The [design specification](robots/v1/docs/spec.md) has the full details.

## Quick start

You need Python 3.11 or newer.

```bash
git clone https://github.com/arachnide-labs/ATTER.git
cd ATTER
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/teleop.py                 # drive with the keyboard
python scripts/teleop.py --scene arena   # bumps, hills, rough and slippery ground
python scripts/walk.py                   # watch the trot; --help lists directions and gaits
pytest                                   # run the tests
```

## Controls

Keys in `scripts/teleop.py`:

| Key | Action |
|---|---|
| W / S | Forward / backward |
| A / D | Left / right |
| Q / E | Turn left / right |
| T | Slow mode on / off |
| G | Terrain mode on / off, for small obstacles |
| Shift (hold) | Rough gait, for slopes and bumps up to 15 mm |
| J | Jump on the spot |
| W, A, S or D (hold) + J | Dash in that direction |
| Space | Stop |
| R | Reset |
| Mouse drag / wheel | Turn the camera / zoom |
| Esc | Close the window |

## Results

All results come from simulation, at 50 servo commands per second, position gain kp 5 and full servo torque. The speeds are steady speeds on flat ground.

| Mode | Commanded speed | Real speed |
|---|---|---|
| Normal | 12.6 cm/s | 11.9 cm/s |
| Slow | 8 cm/s | 7.6 cm/s |
| Terrain | 4 cm/s | 3.9 cm/s |
| Rough | 1 cm/s | 0.98 cm/s |

`scripts/jump_test.py` makes five jumps in a row and reports the worst one:

| Move | Height of the lowest foot | Distance |
|---|---|---|
| Jump on the spot | 30.1 mm | |
| Dash, worst of four directions | 18.0 mm | 71.7 mm |

## Limitations

- The real servos are untested. Servo gains, friction and the masses of the electronics are estimates.
- The rough gait is not reliable on bumps: with 0.1° of IMU noise it failed 11 of 72 bump runs.
- Normal mode is for flat ground. It crosses 4 of the 10 arena zones and exceeds the torque limits there.
- The simulated landing forces depend on the stiffness of the floor and do not predict real forces.

The specification lists [all known limitations](robots/v1/docs/spec.md#15-known-limitations).

## Repository layout

```text
src/atter/        kinematics, gaits, jump and teleop logic, shared by all versions
scripts/          simulation, measurements and model generators
tests/            automated tests
robots/v1/        config, CAD, MJCF models and documentation of version 1
```

[`robots/v1/config.yaml`](robots/v1/config.yaml) is the source of truth for the simulated robot. After editing it, run `python scripts/build_mjcf.py`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
