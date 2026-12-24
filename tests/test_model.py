from pathlib import Path

import mujoco
import numpy as np
import pytest

SCENE = Path(__file__).resolve().parents[1] / "robots" / "v1" / "mjcf" / "scene.xml"
LEGS = ("L1", "L2", "L3", "L4")


@pytest.fixture
def sim():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    mujoco.mj_forward(model, data)
    return model, data


def test_mass_matches_cad_budget(sim):
    model, _ = sim
    mass = model.body_subtreemass[model.body("base").id]
    assert mass == pytest.approx(0.436, abs=0.005)


def test_feet_start_on_floor(sim):
    model, data = sim
    for leg in LEGS:
        geom = data.geom(f"{leg}_foot")
        assert geom.xpos[2] == pytest.approx(model.geom(f"{leg}_foot").size[0], abs=1e-4)


def test_first_leg_points_front_left(sim):
    _, data = sim
    x, y, _ = data.geom("L1_foot").xpos
    assert x > 0 and y > 0


@pytest.mark.parametrize(
    "joint, axis, sign",
    [("coxa", "tangent", 1), ("femur", "z", 1), ("knee", "radius", -1)],
)
def test_joint_sign_convention(sim, joint, axis, sign):
    model, data = sim
    before = data.geom("L1_foot").xpos.copy()
    data.joint(f"L1_{joint}").qpos[0] += 0.1
    mujoco.mj_forward(model, data)
    move = data.geom("L1_foot").xpos - before
    direction = {
        "tangent": np.array([-1, 1, 0]) / np.sqrt(2),
        "radius": np.array([1, 1, 0]) / np.sqrt(2),
        "z": np.array([0, 0, 1]),
    }[axis]
    assert sign * move @ direction > 0.002


def test_stands_still_within_torque_budget(sim):
    model, data = sim
    peak = 0.0
    for step in range(2500):
        mujoco.mj_step(model, data)
        if step > 500:
            peak = max(peak, np.abs(data.actuator_force).max())
    upright = data.body("base").xmat.reshape(3, 3)[2, 2]
    assert upright > 0.999
    assert data.qpos[2] > 0.040
    assert np.abs(data.qvel).max() < 0.01
    assert peak < 0.108  # half of MG90S stall torque
