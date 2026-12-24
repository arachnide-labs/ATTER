import mujoco
import numpy as np
import pytest

from build_arena import arena_path, build
from run_arena import cross, zones
from teleop import Simulation
from walk import load


def surface(scene, x):
    """Height and normal of the terrain at (x, 0.3), beside the robot."""
    _, model = load("v1", scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = np.zeros(1, dtype=np.int32)
    normal = np.zeros(3)
    distance = mujoco.mj_ray(
        model, data, np.array([x, 0.3, 1.0]), np.array([0, 0, -1.0]), None, 1, -1, geom, normal
    )
    return 1.0 - distance, normal


@pytest.mark.parametrize("x", [0.3, 1.0, 2.5])
def test_slope_rises_ten_degrees(x):
    height, normal = surface("slope", x)
    assert height == pytest.approx((x - 0.2) * np.tan(np.radians(10)), abs=1e-6)
    assert np.degrees(np.arccos(normal[2])) == pytest.approx(10)


def test_bump_is_fifteen_millimetres_high():
    assert surface("bump", 0.25)[0] == pytest.approx(0.015)
    assert surface("bump", 0.22)[0] == pytest.approx(0, abs=1e-9)
    assert surface("bump", 0.28)[0] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("scene", ["slope", "bump"])
def test_robot_starts_clear_of_the_obstacle(scene):
    _, model = load("v1", scene)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    mujoco.mj_forward(model, data)
    obstacle = model.geom(scene).id
    assert all(obstacle not in (contact.geom1, contact.geom2) for contact in data.contact)


ARENA = load("v1", "arena")[1]
ZONES = zones(ARENA)


def heights(name, points=60):
    """Ground heights over a zone, away from its edges."""
    data = mujoco.MjData(ARENA)
    mujoco.mj_forward(ARENA, data)
    first, last, y, half = ZONES[name]
    geom = np.zeros(1, dtype=np.int32)
    return np.array([
        [1 - mujoco.mj_ray(ARENA, data, np.array([x, y + dy, 1.0]), np.array([0, 0, -1.0]), None, 1, -1, geom)
         for x in np.linspace(first + 1e-3, last - 1e-3, points)]
        for dy in np.linspace(-0.9 * half, 0.9 * half, 15)
    ])


def test_arena_file_matches_its_generator():
    assert arena_path().read_text() == build(), "run python scripts/build_arena.py"


def test_arena_zones_are_separated_by_flat_ground():
    boxes = list(ZONES.values())
    for i, (first, last, y, half) in enumerate(boxes):
        assert abs(y) - half >= 0.3 - 1e-6  # the aisle where the robot starts
        for other_first, other_last, other_y, _ in boxes[i + 1:]:
            if other_y == y:
                assert max(first, other_first) - min(last, other_last) >= 0.5 - 1e-6


@pytest.mark.parametrize(
    "name, height",
    [("bump_5mm", 0.005), ("bump_10mm", 0.010), ("bump_15mm", 0.015), ("limit_20mm", 0.020),
     ("hill_5deg", 0.5 * np.tan(np.radians(5))), ("hill_10deg", 0.5 * np.tan(np.radians(10)))],
)
def test_arena_obstacle_height(name, height):
    assert heights(name).max() == pytest.approx(height, abs=1e-5)


def test_arena_side_slope_leans_ten_degrees():
    middle = heights("side_slope_10deg")[:, 30]
    step = 0.9 * 0.8 / 14
    assert np.degrees(np.arctan(np.diff(middle)[5:] / step)) == pytest.approx(10, abs=0.1)


@pytest.mark.parametrize("name, limit", [("rough_10mm", 0.010), ("blocks", 0.012)])
def test_arena_random_ground_stays_below_its_limit(name, limit):
    ground = heights(name)
    assert 0.5 * limit < ground.max() <= limit + 1e-6
    assert ground.std() > 0.0005


def test_arena_plate_is_slippery_for_the_feet():
    plate, foot = ARENA.geom("slippery"), ARENA.geom("L1_foot")
    assert plate.priority > foot.priority
    assert plate.friction[0] == pytest.approx(0.2)


def test_only_the_limit_zone_is_red():
    red = {ARENA.geom(i).name for i in range(ARENA.ngeom)
           if ARENA.geom(i).rgba[0] > 0.8 and ARENA.geom(i).rgba[1:3].max() < 0.2}
    assert red == {"limit_20mm"}


def test_teleop_names_the_zone_under_the_robot():
    simulation = Simulation(*load("v1", "arena"))
    assert dict(simulation.status())["Zone"] == "flat"
    first, last, y, _ = ZONES["hill_5deg"]
    simulation.data.qpos[:2] = (first + last) / 2, y
    assert dict(simulation.status())["Zone"] == "hill 5deg"
    assert "Zone" not in dict(Simulation(*load()).status())


def test_robot_crosses_an_arena_zone():
    outcome, *_ = cross(("v1", "hill_5deg", "trot", 0))
    assert outcome == "crossed"
