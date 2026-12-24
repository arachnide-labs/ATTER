"""Generate robots/<version>/mjcf/arena.xml, a test ground with one obstacle per zone.

Usage: python scripts/build_arena.py [v1]

Two rows of zones lie on both sides of an aisle along x, where the robot starts.
Flat ground separates the zones, so each one can be tried or avoided on its own.
Every zone is crossed along x. The random zones come from SEED, so the arena is the
same on every computer. Each zone has a site named zone_<name> that marks its extent.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 1
WIDTH = 0.8  # m, of a zone
GAP = 0.5  # m, flat ground between two zones in a row
ROW_Y = 0.7  # m, centre of a row; leaves an aisle of 0.6 m
FRICTION = "0.8 0.005 0.0001"  # as the floor
LIMIT_COLOUR = "0.85 0.10 0.10 1"  # red: beyond what v1 has to manage
BUMP_LENGTH = 0.04
SIDE_ANGLE = 10  # deg
ROUGH_HEIGHT = 0.010  # m, largest height of the random surface
BLOCK_HEIGHTS = (0.004, 0.012)  # m
SLIPPERY_FRICTION = 0.2
LIFT = 0.0005  # m, height fields lie this much above the floor, or both would flicker


def vec(*v):
    return " ".join(f"{x:.6g}" for x in v)


def ease(s):
    return (1 - np.cos(math.pi * np.clip(s, 0, 1))) / 2


def bump(height, colour="0.55 0.35 0.75 1"):
    def build(name, x, y, rng):
        size = vec(BUMP_LENGTH / 2, WIDTH / 2, height / 2)
        return [], [f'<geom name="{name}" type="box" pos="{vec(x + BUMP_LENGTH / 2, y, height / 2)}" size="{size}" '
                    f'rgba="{colour}" friction="{FRICTION}"/>']
    return BUMP_LENGTH, build


def hill(angle, run=0.5, top=0.4):
    """Up a slope, across a flat top and down a slope."""
    height = run * math.tan(math.radians(angle))

    def build(name, x, y, rng):
        profile = [(0, 0), (run, height), (run + top, height), (2 * run + top, 0)]
        points = [vec(px, side * WIDTH / 2, pz) for side in (-1, 1) for px, pz in profile]
        return (
            [f'<mesh name="{name}" scale="1 1 1" vertex="{"  ".join(points)}"/>'],
            # A mesh is centred on its own centre of mass; the pose below undoes that.
            [f'<geom name="{name}" type="mesh" mesh="{name}" pos="{vec(x, y, 0)}" rgba="0.35 0.50 0.62 1" '
             f'friction="{FRICTION}"/>'],
        )
    return 2 * run + top, build


def height_field(length, spacing, heights, colour):
    """heights(x, y, rng) gives the ground height at the grid points of a zone."""
    def build(name, x, y, rng):
        px = np.linspace(0, length, round(length / spacing) + 1)
        py = np.linspace(-WIDTH / 2, WIDTH / 2, round(WIDTH / spacing) + 1)
        z = heights(*np.meshgrid(px, py), rng)
        z = z - z.min()
        # MuJoCo scales the data to 0..1. As in an image, the first row is at +y.
        rows = "  ".join(" ".join(f"{v:.5g}" for v in row) for row in z[::-1] / z.max())
        size = vec(length / 2, WIDTH / 2, z.max(), 0.01)
        return (
            [f'<hfield name="{name}" nrow="{len(py)}" ncol="{len(px)}" size="{size}" elevation="{rows}"/>'],
            [f'<geom name="{name}" type="hfield" hfield="{name}" pos="{vec(x + length / 2, y, LIFT)}" '
             f'rgba="{colour}" friction="{FRICTION}"/>'],
        )
    return length, build


def side_slope(length=1.6, twist=0.6, foot=0.25):
    """Ground that twists from flat to a sideways slope and back, rising to the left.

    The slope starts foot metres right of the centre line. The twist is long enough to
    keep the climb at the centre line below the sideways angle.
    """
    def heights(x, y, rng):
        share = ease(x / twist) * ease((length - x) / twist)
        return share * math.tan(math.radians(SIDE_ANGLE)) * np.maximum(y + foot, 0)
    return height_field(length, 0.05, heights, "0.25 0.55 0.50 1")


def rough(length=0.8, spacing=0.02):
    def heights(x, y, rng):
        z = rng.uniform(0, ROUGH_HEIGHT - LIFT, x.shape)
        z[:, [0, -1]] = 0  # starts and ends level with the floor
        return z
    return height_field(length, spacing, heights, "0.50 0.40 0.30 1")


def blocks(length=0.8, pitch=0.8 / 13):
    def build(name, x, y, rng):
        geoms = []
        for i in range(round(length / pitch)):
            for j in range(round(WIDTH / pitch)):
                half = rng.uniform(0.010, 0.020, 2)
                height = rng.uniform(*BLOCK_HEIGHTS)
                room = pitch / 2 - math.hypot(*half)  # blocks never overlap
                dx, dy = rng.uniform(-room, room, 2)
                pos = vec(x + (i + 0.5) * pitch + dx, y - WIDTH / 2 + (j + 0.5) * pitch + dy, height / 2)
                geoms.append(f'<geom name="{name}_{i}_{j}" type="box" pos="{pos}" size="{vec(*half, height / 2)}" '
                             f'euler="0 0 {rng.uniform(0, 90):.4g}" rgba="0.80 0.55 0.20 1" friction="{FRICTION}"/>')
        return [], geoms
    return length, build


def slippery(length=0.8, thickness=0.002):
    def build(name, x, y, rng):
        # The feet have priority 1, so the plate needs 2 for its friction to count.
        size = vec(length / 2, WIDTH / 2, thickness / 2)
        return [], [f'<geom name="{name}" type="box" pos="{vec(x + length / 2, y, thickness / 2)}" size="{size}" '
                    f'rgba="0.60 0.80 0.95 1" priority="2" condim="4" friction="{SLIPPERY_FRICTION} 0.005 0.0001"/>']
    return length, build


# Rows from -x to +x: left (+y) and right (-y) of the aisle.
ROWS = {
    1: {
        "bump_5mm": bump(0.005),
        "bump_10mm": bump(0.010),
        "bump_15mm": bump(0.015),
        "hill_5deg": hill(5),
        "hill_10deg": hill(10),
    },
    -1: {
        "side_slope_10deg": side_slope(),
        "rough_10mm": rough(),
        "blocks": blocks(),
        "slippery": slippery(),
        "limit_20mm": bump(0.020, LIMIT_COLOUR),
    },
}


def build(version="v1"):
    rng = np.random.default_rng(SEED)
    assets, geoms = [], []
    for side, zones in ROWS.items():
        x = -(sum(length for length, _ in zones.values()) + GAP * (len(zones) - 1)) / 2
        for name, (length, make) in zones.items():
            zone_assets, zone_geoms = make(name, x, side * ROW_Y, rng)
            assets += zone_assets
            geoms += zone_geoms
            geoms.append(f'<site name="zone_{name}" type="box" group="4" '
                         f'pos="{vec(x + length / 2, side * ROW_Y, 0)}" size="{vec(length / 2, WIDTH / 2, 0.001)}"/>')
            x += length + GAP
    lines = [
        f"<!-- Generated by scripts/build_arena.py with seed {SEED}. Edit the script, not this file. -->",
        f'<mujoco model="atter_{version} arena">',
        '  <include file="scene.xml"/>',
        "  <asset>", *(f"    {line}" for line in assets), "  </asset>",
        "  <worldbody>",
        '    <light directional="true" pos="0 0 3" dir="0.3 0.2 -1" diffuse="0.4 0.4 0.4" castshadow="false"/>',
        *(f"    {line}" for line in geoms), "  </worldbody>",
        "</mujoco>",
    ]
    return "\n".join(lines) + "\n"


def arena_path(version="v1"):
    return ROOT / "robots" / version / "mjcf" / "arena.xml"


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    arena_path(version).write_text(build(version), newline="\n")
    print(arena_path(version))
