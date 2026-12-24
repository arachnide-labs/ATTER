import itertools
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from atter.kinematics import JOINTS, JointLimitError, LegKinematics, UnreachableError

ROBOT = Path(__file__).resolve().parents[1] / "robots" / "v1"
CONFIG = yaml.safe_load((ROBOT / "config.yaml").read_text())
RANGES = np.radians([CONFIG["joints"][j]["range"] for j in JOINTS])
STAND = np.radians([CONFIG["joints"][j]["stand"] for j in JOINTS])
POSITION_TOLERANCE = 1e-6  # m, the MJCF stores six significant digits
ANGLE_TOLERANCE = 1e-5  # rad


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(ROBOT / "mjcf" / "scene.xml"))


@pytest.fixture(params=CONFIG["legs"])
def leg(request):
    return LegKinematics(CONFIG, request.param)


@pytest.fixture
def site(model, leg):
    """Foot site position from MuJoCo, in the body frame of a moved, tilted base."""
    data = mujoco.MjData(model)
    data.qpos[:3] = [0.3, -0.2, 0.5]
    data.qpos[3:7] = np.array([0.8, 0.2, -0.4, 0.4])  # unit quaternion

    def position(angles):
        for joint, angle in zip(JOINTS, angles):
            data.joint(f"{leg.leg}_{joint}").qpos[0] = angle
        mujoco.mj_kinematics(model, data)
        base = data.body("base")
        return base.xmat.reshape(3, 3).T @ (data.site(f"{leg.leg}_foot").xpos - base.xpos)

    return position


def sample_angles():
    """Zero pose, stand, every corner of the joint ranges, and random poses."""
    random = np.random.default_rng(0).uniform(*RANGES.T, size=(500, 3))
    return [np.zeros(3), STAND, *map(np.array, itertools.product(*RANGES)), *random]


def test_forward_matches_mujoco(leg, site):
    for angles in sample_angles():
        np.testing.assert_allclose(
            leg.forward(angles), site(angles), rtol=0, atol=POSITION_TOLERANCE
        )


def test_inverse_recovers_mujoco_angles(leg, site):
    # Rounded mount positions in the MJCF shift the solution by about 2e-6 rad,
    # so poses on a limit are moved inside by ANGLE_TOLERANCE.
    inside = RANGES[:, 0] + ANGLE_TOLERANCE, RANGES[:, 1] - ANGLE_TOLERANCE
    for angles in sample_angles():
        angles = np.clip(angles, *inside)
        solved = leg.inverse(site(angles))
        np.testing.assert_allclose(solved, angles, rtol=0, atol=ANGLE_TOLERANCE)


def test_inverse_accepts_targets_exactly_on_the_limits(leg):
    for angles in map(np.array, itertools.product(*RANGES)):
        solved = leg.inverse(leg.forward(angles))
        np.testing.assert_allclose(solved, angles, rtol=0, atol=1e-9)


def test_inverse_solution_reaches_target_in_mujoco(leg, site):
    stand = site(STAND)
    for offset in itertools.product([-0.008, 0, 0.008], repeat=3):
        target = stand + offset
        np.testing.assert_allclose(
            site(leg.inverse(target)), target, rtol=0, atol=POSITION_TOLERANCE
        )


@pytest.mark.parametrize("joint", range(3), ids=JOINTS)
@pytest.mark.parametrize("side", [0, 1], ids=["lower", "upper"])
def test_target_past_joint_limit_is_rejected(leg, site, joint, side):
    angles = STAND.copy()
    angles[joint] = RANGES[joint, side] + np.radians([-1, 1][side])
    with pytest.raises(JointLimitError, match=JOINTS[joint]) as error:
        leg.inverse(site(angles))
    assert error.value.violations == (JOINTS[joint],)
    np.testing.assert_allclose(error.value.angles, angles, rtol=0, atol=ANGLE_TOLERANCE)


def test_target_past_several_limits_names_them_all(leg, site):
    angles = RANGES[:, 1] + np.radians(1)
    with pytest.raises(JointLimitError) as error:
        leg.inverse(site(angles))
    assert error.value.violations == JOINTS


def from_femur_axis(leg, distance):
    """Body-frame point straight below the femur axis at coxa zero."""
    radius = leg.axis_radius + leg.coxa
    return np.array([radius * np.cos(leg.azimuth), radius * np.sin(leg.azimuth), -distance])


def test_reach_boundary_separates_unreachable_from_joint_limit(leg):
    longest = leg.femur + leg.tibia
    shortest = abs(leg.femur - leg.tibia)
    for distance in (longest + 1e-4, shortest - 1e-4, 1.0, 0.0):
        with pytest.raises(UnreachableError):
            leg.inverse(from_femur_axis(leg, distance))
    # Just inside the boundary a solution exists, but the knee cannot bend that far.
    for distance in (longest - 1e-4, shortest + 1e-4):
        with pytest.raises(JointLimitError) as error:
            leg.inverse(from_femur_axis(leg, distance))
        assert "knee" in error.value.violations


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", range(3))
def test_non_finite_target_is_rejected(leg, bad, axis):
    target = leg.forward(STAND)
    target[axis] = bad
    with pytest.raises(UnreachableError):
        leg.inverse(target)


def test_target_on_coxa_axis_is_rejected(leg):
    axis = leg.axis_radius * np.array([np.cos(leg.azimuth), np.sin(leg.azimuth), 0])
    with pytest.raises(JointLimitError):
        leg.inverse(axis + [0, 0, -0.05])


def test_dimensions_and_limits_come_from_config():
    config = yaml.safe_load((ROBOT / "config.yaml").read_text())
    config["geometry"]["femur"] += 0.010
    config["joints"]["knee"]["range"] = [-40, 10]
    leg = LegKinematics(config, "L1")
    original = LegKinematics(CONFIG, "L1")
    moved = leg.forward(np.zeros(3)) - original.forward(np.zeros(3))
    assert np.linalg.norm(moved) == pytest.approx(0.010)
    with pytest.raises(JointLimitError, match="knee"):
        leg.inverse(leg.forward(STAND))
