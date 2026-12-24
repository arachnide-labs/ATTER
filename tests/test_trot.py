import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from atter.gait import GaitError
from atter.kinematics import LegKinematics
from atter.trot import TrotGait
from walk import load, walk

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "robots" / "v1" / "config.yaml").read_text())
TROT = CONFIG["trot_gait"]
DT = 0.01
V, W = TROT["speed"], TROT["turn_rate"]
COMMANDS = {
    "forward": (V, 0, 0), "backward": (-V, 0, 0), "left": (0, V, 0), "right": (0, -V, 0),
    "turn-left": (0, 0, W), "turn-right": (0, 0, -W), "arc": (V / 2, 0, W / 2),
}
LEGS = [LegKinematics(CONFIG, name) for name in CONFIG["legs"]]


def feet(angles):
    return np.array([leg.forward(q) for leg, q in zip(LEGS, angles.reshape(4, 3))])


def run(gait, command, seconds):
    return np.array([gait.update(command).copy() for _ in range(round(seconds / DT))])


@pytest.mark.parametrize("name", COMMANDS)
def test_two_feet_stay_down_and_do_not_slip(name):
    gait = TrotGait(CONFIG, DT)
    run(gait, COMMANDS[name], 3)
    ground = feet(gait.angles)[:, 2].min()
    before, pose = None, None
    for _ in range(round(2 * TROT["period"] / DT)):
        body = feet(gait.update(COMMANDS[name]))
        x, y, yaw = gait.body
        c, s = math.cos(yaw), math.sin(yaw)
        world = body[:, :2] @ np.array([[c, s], [-s, c]]) + [x, y]
        down = body[:, 2] < ground + 1e-6
        assert down.sum() >= 2
        if before is not None:
            still = down & pose
            np.testing.assert_allclose(world[still], before[still], atol=1e-6)
        before, pose = world, down


def test_diagonal_legs_lift_together():
    gait = TrotGait(CONFIG, DT)
    heights = np.array([feet(q)[:, 2] for q in run(gait, COMMANDS["forward"], 4)])
    np.testing.assert_allclose(heights[:, 0], heights[:, 2], atol=1e-9)
    np.testing.assert_allclose(heights[:, 1], heights[:, 3], atol=1e-9)
    assert np.ptp(heights[:, 0]) == pytest.approx(TROT["lift_height"], rel=0.02)


def test_speed_is_reached_at_the_acceleration_limit():
    gait = TrotGait(CONFIG, DT)
    run(gait, COMMANDS["forward"], 0.5 * V / TROT["acceleration"])
    assert 0 < gait.command[0] < V
    run(gait, COMMANDS["forward"], V / TROT["acceleration"])
    np.testing.assert_allclose(gait.command, COMMANDS["forward"])


def test_zero_command_returns_to_the_standing_pose():
    gait = TrotGait(CONFIG, DT)
    stand = gait.angles.copy()
    run(gait, COMMANDS["arc"], 3)
    assert not gait.standing
    run(gait, (0, 0, 0), 2.5)
    assert gait.standing
    np.testing.assert_allclose(gait.angles, stand, atol=1e-5)


def test_speed_out_of_reach_is_rejected_and_the_gait_goes_on():
    gait = TrotGait(CONFIG, DT)
    with pytest.raises(GaitError, match="speed rejected"):
        run(gait, (0.5, 0, 0), 10)
    run(gait, (0, 0, 0), 10)
    assert gait.standing


@pytest.mark.parametrize("name", COMMANDS)
def test_robot_trots_within_the_torque_budget(name):
    config, model = load()
    command = np.array(COMMANDS[name])
    result = walk(config, model, command, 8, "trot")
    assert not result.fell
    assert result.tilt < 5
    assert result.torque.max() <= config["servo"]["stall_torque"] / 2
    assert result.moved[:2] @ command[:2] + result.moved[2] * command[2] > 0
