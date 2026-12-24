import copy
import math

import mujoco
import numpy as np
import pytest

from atter.gait import CrawlGait, GaitError
from atter.kinematics import JOINTS
from walk import DIRECTIONS, ServoLink, command_for, imu_up, load, longest_run, set_servos, torque_ok, walk

CONFIG, MODEL = load()
GAIT = CONFIG["gait"]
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
    assert torque_ok(CONFIG, "crawl", result)


def test_foot_stops_when_its_corner_of_the_body_rises():
    config = copy.deepcopy(CONFIG)
    config["rough_gait"]["release_height"] = 0  # the stop alone; the release has its own test
    gait = CrawlGait(config, DT, rough=True)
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
    assert torque_ok(config, "rough", result)


@pytest.mark.parametrize("shift", [0, 0.008, 0.016, 0.024])
def test_crosses_bump(shift):
    config, model = load(scene="bump")
    model.geom("bump").pos[0] += shift
    result = walk(config, model, [0.01, 0, 0], 60, "rough")
    assert not result.fell
    assert result.moved[0] > 0.5 + shift
    assert torque_ok(config, "rough", result)


def test_body_rises_only_for_a_step_out_of_reach():
    config, model = load(scene="bump")
    set_servos(model, config, 2, 0.8)
    model.geom("bump").pos[0] += 0.024
    raises = []

    class Recorder(CrawlGait):
        def _plan(self, command, lean, height):
            targets = super()._plan(command, lean, height)  # not reached for a rejected step
            raises.append(height - self.height)
            return targets

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("walk.CrawlGait", Recorder)
        result = walk(config, model, [0.01, 0, 0], 60, "rough")
    assert not result.fell and result.moved[0] > 0.5 + 0.024
    raised = np.array(raises) > 0
    assert 0 < raised.sum() <= 0.1 * len(raises)
    assert max(raises) <= config["rough_gait"]["raise_limit"] + 1e-9


def test_longest_run_restarts_after_a_break():
    flags = np.array([[1, 0], [1, 0], [0, 0], [1, 0], [1, 0], [1, 0], [0, 0]], dtype=bool)
    assert longest_run(flags).tolist() == [3, 0]


@pytest.mark.parametrize("name", ["forward", "turn-left"])
def test_flat_walking_tolerates_imu_noise(name):
    result = walk(CONFIG, MODEL, COMMANDS[name], duration=10, imu_noise=0.3)
    assert not result.fell
    assert torque_ok(CONFIG, "crawl", result)


def land_and_release(rise_after):
    """Tilt the body when the first rough swing is nearly down and return how far the
    landed foot pulls back (m). rise_after(t) is the corner rise in degrees t s later."""
    gait = CrawlGait(CONFIG, DT, rough=True)
    leg = gait.legs[gait.order[0]]
    i = 3 * list(gait.legs).index(leg.leg)
    down = gait.shift_samples + round(0.8 * gait.swing_samples)
    corner = np.array([math.cos(leg.azimuth), math.sin(leg.azimuth), 0])
    heights = []
    while not (gait.targets.size and gait.step_done):
        rise = rise_after((gait.sample - down) * DT) if gait.sample >= down else 0
        angles = gait.update([0, 0, 0], np.array([0, 0, 1]) + corner * math.sin(math.radians(rise)))
        if gait.landed:
            heights.append(leg.forward(angles[i : i + 3])[2])
    assert gait.last_leg == leg.leg
    return heights[-1] - heights[0] if heights else None


def test_landed_foot_pulls_back_until_its_load_drops():
    height = CONFIG["rough_gait"]["release_height"]
    assert land_and_release(lambda t: 0.1) is None  # too small for a landing
    loaded = land_and_release(lambda t: 1)
    eased = land_and_release(lambda t: 1 if t < 0.04 else 0.5)
    assert 0 < eased < loaded <= height + 1e-9


@pytest.mark.parametrize("seed", [0, 1])
def test_imu_noise_does_not_stop_a_foot_in_the_air(seed):
    config, model = load()
    dt = model.opt.timestep
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    gait = CrawlGait(config, dt, rough=True)
    actuators = [model.actuator(f"{leg}_{joint}").id for leg in config["legs"] for joint in JOINTS]
    link = ServoLink(gait.angles, config["servo"]["command_rate"], dt)
    noise = np.random.default_rng(seed)
    heights = []
    landed = False
    for _ in range(round(16 / dt)):
        up = imu_up(data) + noise.normal(0, math.radians(0.1), 3)
        data.ctrl[actuators] = link(gait.update([0.01, 0, 0], up))
        mujoco.mj_step(model, data)
        if gait.landed and not landed:
            foot = model.geom(f"{gait.last_leg}_foot").id
            heights.append(data.geom_xpos[foot][2] - model.geom_size[foot][0])
        landed = gait.landed
    # About 20 steps. Without the landing filter 16 of them stopped in the air.
    assert (np.array(heights) > 0.001).sum() <= 1
