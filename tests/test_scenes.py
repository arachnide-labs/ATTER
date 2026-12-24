import mujoco
import numpy as np
import pytest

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
