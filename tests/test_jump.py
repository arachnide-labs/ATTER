import copy
import math

import numpy as np
import pytest

from atter.jump import Jump
from atter.kinematics import JOINTS
from atter.teleop import JUMP, Teleop
from atter.trot import TrotGait
from jump_test import KPS, MIN_LIFT, measure, problems
from teleop import KEYS, Simulation
from walk import load, set_servos

CONFIG = load()[0]
STAND = np.tile(np.radians([CONFIG["joints"][joint]["stand"] for joint in JOINTS]), 4)
LEVEL = np.array([0, 0, 1.0])
DT = 0.02


def up_at(degrees):
    return np.array([math.sin(math.radians(degrees)), 0, math.cos(math.radians(degrees))])


def update(teleop, seconds, up=LEVEL):
    return np.array([teleop.update(up).copy() for _ in range(round(seconds / DT))])


def finish_jump(teleop):
    assert teleop.jump
    while teleop.jump:
        angles = teleop.update(LEVEL)
    return angles


def test_sequence_moves_all_legs_alike_and_ends_in_the_standing_pose():
    start = STAND + 0.05
    jump = Jump(CONFIG, 0.002, start)
    targets = []
    while not jump.done:
        targets.append(jump.update())
    targets = np.array(targets)
    np.testing.assert_allclose(targets[-1], STAND)
    np.testing.assert_allclose(targets[0], start + (jump.targets[19] - start) / 20)  # no leap at the start
    legs = targets.reshape(len(targets), 4, 3)
    assert np.abs(legs - legs[:, :1]).max() < 1e-12
    ranges = np.radians([CONFIG["joints"][joint]["range"] for joint in JOINTS])
    assert (legs >= ranges[:, 0]).all() and (legs <= ranges[:, 1]).all()
    # The targets change only once per servo command.
    changes = np.flatnonzero(np.abs(np.diff(targets, axis=0)).max(axis=1) > 0) + 1
    assert (changes % 10 == 0).all()


def test_pose_outside_the_joint_range_is_rejected():
    config = copy.deepcopy(CONFIG)
    config["jump"]["phases"][1]["femur"] = -21
    with pytest.raises(ValueError, match="femur -21"):
        Jump(config, DT, STAND)


@pytest.mark.parametrize("noise", [0, 0.1])
@pytest.mark.parametrize("torque", [0.8, 1.0])
@pytest.mark.parametrize("kp", KPS)
def test_five_jumps_in_a_row_meet_every_requirement(kp, torque, noise):
    config, model = load()
    set_servos(model, config, kp, torque)
    results = measure(config, model, 5, noise)
    assert len(results) == 5
    assert problems(config, results, torque) == []


@pytest.mark.parametrize(
    "change, problem",
    [
        ({}, None), ({"lift": 24.9}, "lift"), ({"landing": 4.01}, "landing"), ({"stall": 0.122}, "stall"),
        ({"tilt": 5.1}, "tilt"), ({"slide": 10.1}, "slide"), ({"floor": 1}, "floor"),
        ({"speed": 0.02}, "not stable"), ({"fell": True}, "fell"), ({"refused": "tilted"}, "refused"),
    ],
)
def test_one_bad_jump_fails_the_test(change, problem):
    good = dict(lift=25, landing=4, stall=0.12, tilt=5, slide=10, floor=0, refused="", fell=False, speed=0, sink=0)
    assert problems(CONFIG, [good, good | change], 1.0) == ([problem] if problem else [])
    # Weaker servos may jump lower and stall longer.
    assert problems(CONFIG, [good | {"lift": 20, "stall": 0.15}], 0.8) == []


def test_jump_is_refused_with_the_reason():
    teleop = Teleop(CONFIG, DT)
    assert JUMP in KEYS.values()

    teleop.press("W")
    update(teleop, 2)
    teleop.press(JUMP)
    update(teleop, DT)
    assert not teleop.jump and "moving" in teleop.notice

    teleop.release("W")
    while teleop.gait.command.any():
        update(teleop, DT)
    assert not teleop.standing
    teleop.press(JUMP)
    update(teleop, DT)
    assert not teleop.jump and "stepping" in teleop.notice

    update(teleop, 3)
    assert teleop.standing
    teleop.press(JUMP)
    update(teleop, DT, up_at(3.1))
    assert not teleop.jump and "tilted 3.1 deg" in teleop.notice

    teleop.press(JUMP)
    update(teleop, DT, up_at(2.9))
    assert teleop.jump and teleop.notice == ""
    teleop.press(JUMP)
    update(teleop, DT)
    assert "already" in teleop.notice


def test_two_jumps_are_two_seconds_apart():
    teleop = Teleop(CONFIG, DT)
    teleop.press(JUMP)
    update(teleop, DT)
    finish_jump(teleop)
    update(teleop, 1.9)
    teleop.press(JUMP)
    update(teleop, DT)
    assert not teleop.jump and "wait" in teleop.notice
    update(teleop, 0.1)
    teleop.press(JUMP)
    update(teleop, DT)
    assert teleop.jump


def test_movement_keys_do_nothing_during_the_jump():
    teleop, quiet = Teleop(CONFIG, DT), Teleop(CONFIG, DT)
    teleop.press(JUMP)
    quiet.press(JUMP)
    update(teleop, DT), update(quiet, DT)
    teleop.press("W")
    while teleop.jump:
        np.testing.assert_array_equal(teleop.update(LEVEL), quiet.update(LEVEL))
    np.testing.assert_allclose(update(teleop, 1), np.tile(STAND, (50, 1)))  # still held: no start
    teleop.release("W")
    teleop.press("W")
    walked = update(teleop, 2)
    fresh = TrotGait(CONFIG, DT)
    speed = [CONFIG["trot_gait"]["speed"], 0, 0]
    np.testing.assert_allclose(walked, [fresh.update(speed).copy() for _ in range(100)], atol=1e-9)


@pytest.mark.parametrize("keys", ["", "T", "G", ["SHIFT"]])
def test_jumps_between_walks_in_every_mode(keys):
    simulation = Simulation(*load())
    teleop = simulation.teleop
    steps = round(1 / simulation.model.opt.timestep)

    def simulate(seconds):
        for _ in range(round(seconds * steps)):
            simulation.step()

    assert "none yet" in dict(simulation.status())["Last jump"]
    for key in keys:
        teleop.press(key)
    teleop.press("W")
    simulate(4)
    teleop.release("W")
    simulate(6)
    assert teleop.standing
    mode = teleop.wanted
    simulation.max_tilt = 0
    teleop.press(JUMP)
    simulate(0.1)
    assert simulation.jumping and dict(simulation.status())["State"].startswith("jumping")
    assert "(limit 0.12 s)" in dict(simulation.status())["Load"]
    while teleop.jump:
        simulation.step()
        assert not simulation.over_budget()
    simulate(0.1)
    assert simulation.jump_height * 1000 >= MIN_LIFT and simulation.max_tilt < 5
    assert f"{simulation.jump_height * 1000:.0f} mm (simulation only)" == dict(simulation.status())["Last jump"]
    assert teleop.standing and teleop.wanted == mode and simulation.message() == ""
    before = simulation.data.qpos[0]
    teleop.press("W")
    simulate(5)
    assert simulation.data.qpos[0] - before > 0.03
    assert not simulation.fell and simulation.message() == ""
