import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from acceptance import torque_ok
from atter.gait import GaitError
from atter.kinematics import LegKinematics
from atter.trot import TrotGait
from run_arena import cross
from walk import TERRAIN_MAX_OVER_BUDGET, TERRAIN_MAX_RMS, TROT_MAX_OVER_BUDGET, TROT_MAX_PEAK, TROT_MAX_RMS, GAITS, Result, load, walk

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
    run(gait, COMMANDS["forward"], V / TROT["acceleration"] + 5 * TROT["smoothing"])
    np.testing.assert_allclose(gait.command, COMMANDS["forward"])


def test_zero_command_stops_with_the_feet_under_the_body():
    gait = TrotGait(CONFIG, DT)
    run(gait, COMMANDS["arc"], 3)
    assert not gait.standing
    run(gait, (0, 0, 0), 3)
    assert gait.standing
    np.testing.assert_allclose(feet(gait.angles), gait.footholds, atol=1e-6)


def test_speed_out_of_reach_is_rejected_and_the_gait_goes_on():
    gait = TrotGait(CONFIG, DT)
    with pytest.raises(GaitError, match="speed rejected"):
        run(gait, (0.5, 0, 0), 10)
    run(gait, (0, 0, 0), 10)
    assert gait.standing


@pytest.mark.parametrize("name", COMMANDS)
def test_robot_trots_slowly_within_the_torque_budget(name):
    config, model = load()
    command = np.array(COMMANDS[name]) * config["slow_gait"]["speed"] / V
    result = walk(config, model, command, 8, "slow")
    assert not result.fell
    assert result.tilt < 5
    assert result.torque.max() <= config["servo"]["stall_torque"] / 2
    assert result.moved[:2] @ command[:2] + result.moved[2] * command[2] > 0


# Two unit commands that alternate faster than a round of steps settles.
SUDDEN = {
    "reverse": ((1, 0, 0), (-1, 0, 0)),
    "sideways": ((1, 0, 0), (0, 1, 0)),
    "stop": ((0.5, 0.5, 0), (0, 0, 0)),
    "stop-in-arc": ((0.5, 0, 0.5), (0, 0, 0)),
    "enter-turn": ((1, 0, 0), (0.5, 0, 0.5)),
    "leave-turn": ((0, 0, 1), (1, 0, 0)),
    "weave": ((0.5, 0, 0.5), (0.5, 0, -0.5)),
}


@pytest.mark.parametrize("mode", ["trot", "slow", "terrain"])
@pytest.mark.parametrize("name", SUDDEN)
def test_sudden_moves_keep_the_torque_criterion(name, mode):
    config, model = load()
    g = config[GAITS[mode]]
    commands = np.array(SUDDEN[name]) * [g["speed"], g["speed"], g["turn_rate"]]
    result = walk(config, model, lambda t: commands[int(t / 1.13) % 2], 9, mode)
    assert not result.fell and result.tilt < (7 if mode == "terrain" else 5)
    if mode == "trot":
        assert result.torque.max() <= TROT_MAX_PEAK
        assert result.over_budget.max() <= TROT_MAX_OVER_BUDGET
        assert result.rms.max() < TROT_MAX_RMS
    elif mode == "terrain":  # peaks may reach stall
        assert result.over_budget.max() <= TERRAIN_MAX_OVER_BUDGET
        assert result.rms.max() < TERRAIN_MAX_RMS
    else:
        assert result.torque.max() <= config["servo"]["stall_torque"] / 2


@pytest.mark.parametrize(
    "peak, over, rms, trot_ok",
    [(0.14, 0.05, 0.069, True), (0.141, 0.05, 0.06, False), (0.14, 0.051, 0.06, False), (0.14, 0.05, 0.07, False)],
)
def test_only_the_normal_trot_accepts_torque_above_the_budget(peak, over, rms, trot_ok):
    values = (np.full((4, 3), value) for value in (peak, rms, over, 0))
    result = Result(np.zeros(3), np.zeros(3), 0.0, *values, False)
    budget = CONFIG["servo"]["stall_torque"] / 2
    assert torque_ok("scene", "trot", result, budget) is trot_ok
    assert not torque_ok("scene", "slow", result, budget)


@pytest.mark.parametrize("over, rms, terrain_ok", [(0.06, 0.079, True), (0.061, 0.07, False), (0.06, 0.08, False)])
def test_terrain_mode_accepts_stall_only_for_a_moment(over, rms, terrain_ok):
    stall = CONFIG["servo"]["stall_torque"]
    values = (np.full((4, 3), value) for value in (stall, rms, over, 0.05))
    result = Result(np.zeros(3), np.zeros(3), 0.0, *values, False)
    assert torque_ok("scene", "terrain", result, stall / 2) is terrain_ok
    assert not torque_ok("scene", "trot", result, stall / 2)


def test_mode_changes_only_at_the_start_of_a_step():
    gait = TrotGait(CONFIG, DT)
    changes = 0
    for _ in range(400):
        gait.update(COMMANDS["forward"])
        if gait.step_start:
            down = gait._progress() % 1 == 0
            assert down.all()
            gait.set_terrain(not gait.terrain)
            changes += 1
        else:
            with pytest.raises(RuntimeError, match="start of a step"):
                gait.set_terrain(not gait.terrain)
    assert changes > 5


@pytest.mark.parametrize("name", COMMANDS)
def test_changing_the_mode_neither_jumps_nor_slips(name):
    gait = TrotGait(CONFIG, DT)
    command = np.array(COMMANDS[name]) * 0.8
    before = None
    angles = [gait.angles]
    for i in range(1000):
        if gait.step_start and gait.terrain != (i // 150 % 2 == 1):
            gait.set_terrain(not gait.terrain)
        angles.append(gait.update(command).copy())
        c, s = math.cos(gait.body[2]), math.sin(gait.body[2])
        world = gait.feet[:, :2] @ np.array([[c, s], [-s, c]]) + gait.body[:2]
        still = gait._progress() >= 1
        if before is not None:
            both = still & before[1]
            np.testing.assert_allclose(world[both], before[0][both], atol=1e-6)
        before = world, still
    assert np.abs(np.diff(angles, axis=0)).max() / DT < CONFIG["servo"]["no_load_speed"]


@pytest.mark.parametrize("zone", ["bump_5mm", "blocks", "side_slope_10deg"])
@pytest.mark.parametrize("attempt", range(3))
def test_terrain_mode_crosses(zone, attempt):
    assert cross(("v1", zone, "terrain", attempt))[0] == "crossed"
