import copy
import math

import numpy as np
import pytest

from atter.jump import Jump
from atter.kinematics import JOINTS, LegKinematics
from atter.teleop import DASHES, JUMP, Teleop
from atter.trot import TrotGait
from jump_test import JUMP_LIMITS, KPS, measure, problems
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
    good = dict(far=0, turn=9, lift=25, landing=4, stall=0.12, tilt=5, slide=10, floor=0, refused="", fell=False, speed=0, sink=0)
    assert problems(CONFIG, [good, good | change], 1.0) == ([problem] if problem else [])
    # Weaker servos may jump lower and stall longer.
    assert problems(CONFIG, [good | {"lift": 20, "stall": 0.15}], 0.8) == []


def test_jump_is_refused_with_the_reason():
    teleop = Teleop(CONFIG, DT)
    assert JUMP in KEYS.values()

    teleop.press("W")
    update(teleop, 2)
    teleop.release("W")
    teleop.press(JUMP)
    update(teleop, DT)
    assert not teleop.jump and "moving" in teleop.notice
    teleop.press("Q")
    teleop.press(JUMP)
    update(teleop, DT)
    assert not teleop.jump and "moving" in teleop.notice  # only W, A, S and D make a dash
    teleop.release("Q")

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
    while not teleop.standing:
        simulation.step()
    mode = teleop.wanted
    teleop.press(JUMP)
    simulation.step()
    assert not teleop.jump and "getting ready" in dict(simulation.status())["State"]
    for _ in range(5 * steps):
        if teleop.jump:
            break
        simulation.step()
    start = simulation.data.qpos[:2].copy()
    simulation.max_tilt = 0
    simulate(0.1)
    assert simulation.jumping and dict(simulation.status())["State"].startswith("jumping")
    assert "(limit 0.12 s)" in dict(simulation.status())["Load"]
    while teleop.jump:
        simulation.step()
        assert not simulation.over_budget()
    assert math.dist(start, simulation.data.qpos[:2]) * 1000 <= JUMP_LIMITS["slide"]
    simulate(0.1)
    assert simulation.jump_height * 1000 >= JUMP_LIMITS["lift"][0] and simulation.max_tilt < 5
    assert f"{simulation.jump_height * 1000:.0f} mm (simulation only)" == dict(simulation.status())["Last jump"]
    assert teleop.standing and teleop.wanted == mode and simulation.message() == ""
    before = simulation.data.qpos[0]
    teleop.press("W")
    simulate(5)
    assert simulation.data.qpos[0] - before > 0.03
    assert not simulation.fell and simulation.message() == ""


def test_dash_pattern_turns_with_the_direction():
    """The same foot positions relative to the dash, for the legs moved round by one."""
    legs = [LegKinematics(CONFIG, name) for name in CONFIG["legs"]]

    def feet(key):
        targets = Jump(CONFIG, DT, STAND, DASHES[key]).targets
        return np.array([[leg.forward(q) for leg, q in zip(legs, row.reshape(-1, 3))] for row in targets])

    forward = feet("W")
    for key, turns in (("A", 1), ("S", 2), ("D", 3)):
        c, s = round(math.cos(turns * math.pi / 2)), round(math.sin(turns * math.pi / 2))
        turned = forward @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        np.testing.assert_allclose(feet(key), np.roll(turned, turns, axis=1), atol=1e-9)
    assert not Jump(CONFIG, DT, STAND).dash and Jump(CONFIG, DT, STAND, (1, 0)).dash


@pytest.mark.parametrize("direction", [(0.5, 0.5), (1, 1), (2, 0)])
def test_dash_goes_along_one_axis_only(direction):
    with pytest.raises(ValueError, match="one axis"):
        Jump(CONFIG, DT, STAND, direction)


def test_dash_pose_out_of_reach_is_rejected():
    config = copy.deepcopy(CONFIG)
    config["dash"]["phases"][0]["shift"] = 0.08
    with pytest.raises(ValueError, match="dash pose"):
        Jump(config, DT, STAND, (1, 0))


@pytest.mark.parametrize("torque", [0.8, 1.0])
@pytest.mark.parametrize("kp", KPS)
@pytest.mark.parametrize("key", DASHES)
def test_five_dashes_in_a_row_meet_every_requirement(key, kp, torque):
    config, model = load()
    set_servos(model, config, kp, torque)
    results = measure(config, model, 5, 0.1, key)
    assert len(results) == 5
    assert problems(config, results, torque, key) == []


@pytest.mark.parametrize(
    "change, problem",
    [
        ({}, None), ({"far": 59.9}, "far"), ({"lift": 11.9}, "lift"), ({"landing": 4.01}, "landing"),
        ({"stall": 0.152}, "stall"), ({"tilt": 8.1}, "tilt"), ({"slide": 10.1}, "slide"),
        ({"turn": 3.1}, "turn"), ({"floor": 1}, "floor"), ({"fell": True}, "fell"),
    ],
)
def test_one_bad_dash_fails_the_test(change, problem):
    good = dict(far=60, lift=12, landing=4, stall=0.15, tilt=8, slide=10, turn=3, floor=0, refused="", fell=False,
                speed=0, sink=0)
    assert problems(CONFIG, [good, good | change], 1.0, "W") == ([problem] if problem else [])
    assert problems(CONFIG, [good | {"far": 50, "lift": 8}], 0.8, "W") == []


def test_dash_refusals():
    teleop = Teleop(CONFIG, DT)
    teleop.press("W"), teleop.press("A"), teleop.press(JUMP)
    assert "only one" in teleop.notice and teleop.request is None

    teleop = Teleop(CONFIG, DT)
    teleop.press("D"), teleop.press(JUMP)
    update(teleop, DT, up_at(3.1))
    assert not teleop.jump and not teleop.jump_waiting and "tilted" in teleop.notice

    teleop = Teleop(CONFIG, DT)
    teleop.press("D"), teleop.press(JUMP)
    update(teleop, DT)
    assert teleop.jump.direction.tolist() == [0, -1]
    finish_jump(teleop)
    teleop.release("D"), teleop.press("D"), teleop.press(JUMP)
    update(teleop, DT)
    assert not teleop.jump and not teleop.jump_waiting and "wait" in teleop.notice


def test_stop_calls_a_waiting_dash_off():
    teleop = Teleop(CONFIG, DT)
    teleop.press("W")
    update(teleop, 2)
    teleop.press(JUMP)
    update(teleop, DT)
    assert teleop.jump_waiting
    teleop.press("SPACE")
    update(teleop, 6)
    assert teleop.standing and not teleop.jump and not teleop.jump_waiting


@pytest.mark.parametrize("key", DASHES)
@pytest.mark.parametrize("mode", ["", "T", "G", ["SHIFT"]])
def test_walking_robot_stops_and_dashes_that_way(mode, key):
    simulation = Simulation(*load())
    teleop, data = simulation.teleop, simulation.data
    for name in [*mode, key]:
        teleop.press(name)
    for _ in range(1700):
        simulation.step()
    teleop.press(JUMP)
    simulation.step()
    assert teleop.jump_waiting and dict(simulation.status())["State"].startswith("stopping for a dash")
    for _ in range(5000):
        gait_standing = teleop.standing
        simulation.step()
        if teleop.jump:
            break
    assert gait_standing and simulation.jumping
    assert teleop.still * simulation.model.opt.timestep >= 0.5
    simulation.max_tilt = 0
    start, matrix = data.qpos[:2].copy(), data.body("base").xmat.reshape(3, 3)[:2, :2].copy()
    while teleop.jump:
        simulation.step()
        assert not simulation.over_budget()
    along, across = (data.qpos[:2] - start) @ matrix @ np.array([DASHES[key], np.roll(DASHES[key], 1)]).T * 1000
    assert along >= 60 and abs(across) <= 10
    assert simulation.jump_height * 1000 >= 12 and simulation.max_tilt <= 8
    assert "mm high" in dict(simulation.status())["Last jump"] and "simulation only" in dict(simulation.status())["Last jump"]
    # The key is still held: the robot stands until it is pressed again.
    for _ in range(300):
        simulation.step()
    assert teleop.standing
    teleop.release(key), teleop.press(key)
    for _ in range(300):
        simulation.step()
    assert not teleop.standing and not simulation.fell and simulation.message() == ""
