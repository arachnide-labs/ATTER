import copy

import numpy as np
import pytest

from atter.gait import CrawlGait, GaitError
from atter.kinematics import JOINTS
from acceptance import torque_ok
from walk import DIRECTIONS, Result, command_for, load, longest_run, walk

CONFIG, MODEL = load()
GAIT = CONFIG["gait"]
TORQUE_BUDGET = CONFIG["servo"]["stall_torque"] / 2
RANGES = np.radians([CONFIG["joints"][joint]["range"] for joint in JOINTS])
DT = 0.005
COMMANDS = {name: command_for(name, speed=0.02, turn_rate=0.2) for name in DIRECTIONS}


def config_with(**gait):
    config = copy.deepcopy(CONFIG)
    config["gait"].update(gait)
    return config


def feet_in_body(gait, targets):
    """Foot positions from joint targets, shape (samples, legs, 3)."""
    legs = list(gait.legs.values())
    return np.array([
        [leg.forward(q) for leg, q in zip(legs, row.reshape(-1, 3))] for row in targets
    ])


def to_ground(pose, points):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [pose[0], pose[1], 0]


@pytest.mark.parametrize("command", COMMANDS.values(), ids=COMMANDS)
def test_body_is_supported_before_one_leg_swings(command):
    gait = CrawlGait(CONFIG, DT)
    names = list(gait.legs)
    for _ in range(20):  # past the acceleration
        ground_before = np.array(list(gait.feet().values()))
        feet = feet_in_body(gait, gait.step(command))
        lifted = names.index(gait.last_leg)
        stance = [i for i in range(len(names)) if i != lifted]
        height = feet[:, :, 2] - ground_before[:, 2]

        # Every foot is down during the shift, and only one leaves the ground after it.
        np.testing.assert_allclose(height[: gait.shift_samples], 0, atol=1e-9)
        np.testing.assert_allclose(height[:, stance], 0, atol=1e-9)

        # The body has reached its goal before the swing and stays there.
        swing = to_ground(gait.body, feet[gait.shift_samples - 1:])
        np.testing.assert_allclose(
            swing[:, stance], np.broadcast_to(ground_before[stance], swing[:, stance].shape), atol=1e-9
        )
        triangle = ground_before[stance, :2]
        for start, end in zip(triangle, np.roll(triangle, -1, axis=0)):
            edge = (end - start) / np.linalg.norm(end - start)
            offset = gait.body[:2] - start
            assert edge[0] * offset[1] - edge[1] * offset[0] >= GAIT["support_margin"] - 1e-9

        # The highest point is in the middle of the stride.
        path = swing[:, lifted]
        top = path[:, 2].argmax()
        assert top == gait.swing_samples // 2
        assert path[top, 2] - path[0, 2] == pytest.approx(GAIT["lift_height"])
        np.testing.assert_allclose(path[top, :2], (path[0, :2] + path[-1, :2]) / 2, atol=1e-9)


@pytest.mark.parametrize("command", COMMANDS.values(), ids=COMMANDS)
def test_targets_respect_joint_and_servo_limits(command):
    gait = CrawlGait(CONFIG, DT)
    previous = gait.angles
    for _ in range(20):  # past the acceleration
        targets = gait.step(command)
        joints = targets.reshape(-1, 3)
        assert (joints >= RANGES[:, 0] - 1e-6).all() and (joints <= RANGES[:, 1] + 1e-6).all()
        speed = np.abs(np.diff(targets, axis=0, prepend=previous[None])) / DT
        assert speed.max() <= CONFIG["servo"]["no_load_speed"]
        previous = targets[-1]


def test_path_follows_command():
    gait = CrawlGait(config_with(acceleration=1000), DT)  # full speed at once
    vx, vy, rate = command = [0.005, 0.0025, 0.05]
    for _ in range(8):
        gait.step(command)
    # Closed form of a constant body-frame velocity on a circular arc.
    angle = rate * 8 * gait.step_time
    expected = [
        (vx * np.sin(angle) - vy * (1 - np.cos(angle))) / rate,
        (vx * (1 - np.cos(angle)) + vy * np.sin(angle)) / rate,
        angle,
    ]
    np.testing.assert_allclose(gait.reference, expected, atol=1e-9)


@pytest.mark.parametrize(
    "gait_change, command, reason",
    [
        ({}, [0.10, 0, 0], "knee"),  # stride too long
        ({}, [0, 0, 1.0], "coxa"),  # turn too far per step
        ({"lift_height": 0.060}, [0.02, 0, 0], "deg outside"),  # fails only during the swing
        ({"swing_time": 0.05}, [0.02, 0, 0], "rad/s"),  # servo too slow
    ],
    ids=["stride", "turn", "lift", "servo-speed"],
)
def test_bad_step_is_rejected_and_leaves_state_unchanged(gait_change, command, reason):
    gait = CrawlGait(config_with(**gait_change), DT)
    with pytest.raises(GaitError, match=reason):
        for _ in range(60):
            before = copy.deepcopy(vars(gait))
            gait.step(command)
    for key in ("reference", "body", "angles", "command", "order", "last_leg"):
        np.testing.assert_equal(getattr(gait, key), before[key])


def test_only_the_middle_of_the_swing_breaks_the_limit():
    """Endpoints of the swing are fine, so checking footholds alone would miss it."""
    gait = CrawlGait(config_with(lift_height=0.060), DT)
    flat = CrawlGait(config_with(lift_height=0.0), DT)
    flat.step([0, 0, 0])
    with pytest.raises(GaitError, match="deg outside"):
        gait.step([0, 0, 0])


def test_speed_changes_are_limited():
    gait = CrawlGait(CONFIG, DT)
    limit = GAIT["acceleration"] * gait.step_time
    previous = gait.command
    for command in [[0.02, 0, 0]] * 12 + [[-0.02, 0, 0]] * 20:
        gait.step(command)
        assert np.abs(gait.command - previous).max() <= limit + 1e-12
        previous = gait.command
    np.testing.assert_allclose(previous, [-0.02, 0, 0])


@pytest.mark.parametrize("first", COMMANDS)
@pytest.mark.parametrize("second", COMMANDS)
def test_direction_can_change_without_stopping(first, second):
    for steps in range(8, 12):  # change after each of the four legs
        gait = CrawlGait(CONFIG, 0.02)
        for command in [COMMANDS[first]] * steps + [COMMANDS[second]] * 14:
            gait.step(command)


@pytest.mark.parametrize("name", COMMANDS)
def test_walks_in_simulation(name):
    result = walk(CONFIG, MODEL, COMMANDS[name], duration=10)
    assert not result.fell
    assert result.tilt < 2
    np.testing.assert_allclose(result.moved[:2], result.planned[:2], atol=0.02)
    assert result.moved[2] == pytest.approx(result.planned[2], abs=np.radians(5))
    assert result.torque.max() < TORQUE_BUDGET


def test_foot_stops_when_its_corner_of_the_body_rises():
    gait = CrawlGait(CONFIG, DT, rough=True)
    level, apex = np.array([0, 0, 1.0]), gait.shift_samples + gait.swing_samples // 2
    for _ in range(apex + 5):
        gait.update([0, 0, 0], level)
    azimuth = gait.legs[gait.last_leg].azimuth
    corner = np.array([np.cos(azimuth), np.sin(azimuth), 0]) * np.sin(np.radians(1))

    before = gait.angles
    assert not np.allclose(gait.update([0, 0, 0], level - corner), before)  # sinking is ignored
    for _ in range(5):
        gait.update([0, 0, 0], level + corner)
    held = gait.angles
    while gait.sample < len(gait.targets):
        np.testing.assert_array_equal(gait.update([0, 0, 0], level + corner), held)


@pytest.mark.parametrize("uphill", [0, 60, 180, 270])
def test_body_is_supported_along_gravity_on_a_slope(uphill):
    """Standing parallel to a slope, the plan must shift the body uphill."""
    direction = np.radians(uphill)
    lean = -np.sin(np.radians(10)) * np.array([np.cos(direction), np.sin(direction)])
    gait = CrawlGait(CONFIG, DT)
    for _ in range(4):
        targets = gait.step([0, 0, 0], lean)
        gait.angles = targets[gait.shift_samples - 1]  # end of the shift, all feet down
        feet = gait.feet(lean)
        lifted = list(feet).index(gait.last_leg)
        points = np.array(list(feet.values()))[:, :2]
        after, before = points[(lifted + 1) % 4], points[lifted - 1]
        edge = (before - after) / np.linalg.norm(before - after)
        margin = np.array([edge[1], -edge[0]]) @ (gait.body[:2] - after)
        assert margin >= GAIT["support_margin"] - 1e-6
        gait.angles = targets[-1]


@pytest.mark.parametrize("imu_noise", [0, 0.1])
def test_climbs_slope_within_torque_budget(imu_noise):
    config, model = load(scene="slope")
    result = walk(config, model, [0.01, 0, 0], 60, "rough", imu_noise=imu_noise)
    assert not result.fell
    assert result.moved[0] > 0.45
    assert result.torque.max() < TORQUE_BUDGET


@pytest.mark.parametrize("shift", [0, 0.008, 0.016, 0.024])
def test_crosses_bump(shift):
    config, model = load(scene="bump")
    model.geom("bump").pos[0] += shift
    result = walk(config, model, [0.01, 0, 0], 60, "rough")
    assert not result.fell
    assert result.moved[0] > 0.5 + shift
    assert torque_ok("bump", "rough", result, TORQUE_BUDGET)


def test_longest_run_restarts_after_a_break():
    flags = np.array([[1, 0], [1, 0], [0, 0], [1, 0], [1, 0], [1, 0], [0, 0]], dtype=bool)
    assert longest_run(flags).tolist() == [3, 0]


@pytest.mark.parametrize(
    "peak, over, stall, rms, bump_ok",
    [
        (0.216, 0.3, 0.05, 0.05, True),
        (0.216, 0.31, 0.05, 0.05, False),
        (0.216, 0.3, 0.06, 0.05, False),
        (0.216, 0.3, 0.05, 0.108, False),
    ],
)
def test_only_the_bump_accepts_short_torque_peaks(peak, over, stall, rms, bump_ok):
    values = (np.full((4, 3), value) for value in (peak, rms, over, stall))
    result = Result(np.zeros(3), np.zeros(3), 0.0, *values, False)
    assert torque_ok("bump", "rough", result, TORQUE_BUDGET) is bump_ok
    assert not torque_ok("slope", "rough", result, TORQUE_BUDGET)
    assert not torque_ok("scene", "slow", result, TORQUE_BUDGET)


@pytest.mark.parametrize("name", ["forward", "turn-left"])
def test_flat_walking_tolerates_imu_noise(name):
    result = walk(CONFIG, MODEL, COMMANDS[name], duration=10, imu_noise=0.3)
    assert not result.fell
    assert result.torque.max() < TORQUE_BUDGET
