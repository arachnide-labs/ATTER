import itertools
from pathlib import Path

import numpy as np
import pytest
import yaml

from atter.gait import GaitError
from atter.trot import TrotGait
from atter.teleop import MOVES, Teleop, command_from_keys
from teleop import Simulation
from walk import load

ROBOT = Path(__file__).resolve().parents[1] / "robots" / "v1"
CONFIG = yaml.safe_load((ROBOT / "config.yaml").read_text())
SPEED, TURN = CONFIG["trot_gait"]["speed"], CONFIG["trot_gait"]["turn_rate"]
LEVEL = np.array([0, 0, 1.0])
DT = 0.02
COMBINATIONS = [
    [key for key in keys if key]
    for keys in itertools.product(["", "W", "S"], ["", "A", "D"], ["", "Q", "E"], ["", "SHIFT"])
]


def run(teleop, seconds):
    return np.array([teleop.update(LEVEL).copy() for _ in range(round(seconds / DT))])


@pytest.mark.parametrize(
    "keys, expected",
    [
        ("", (0, 0, 0)),
        ("W", (SPEED, 0, 0)),
        ("S", (-SPEED, 0, 0)),
        ("A", (0, SPEED, 0)),
        ("D", (0, -SPEED, 0)),
        ("Q", (0, 0, TURN)),
        ("E", (0, 0, -TURN)),
        ("WS", (0, 0, 0)),
        ("WSA", (0, SPEED, 0)),
        ("WD", (SPEED / 2, -SPEED / 2, 0)),
        ("WQ", (SPEED / 2, 0, TURN / 2)),
    ],
)
def test_command_from_keys(keys, expected):
    command, rough = command_from_keys(set(keys), CONFIG)
    np.testing.assert_allclose(command, expected)
    assert not rough


def test_shift_selects_the_rough_gait_and_its_speed():
    command, rough = command_from_keys({"SHIFT", "W"}, CONFIG)
    np.testing.assert_allclose(command, [CONFIG["rough_gait"]["speed"], 0, 0])
    assert rough


@pytest.mark.parametrize("keys", COMBINATIONS, ids="+".join)
def test_every_combination_walks_without_a_rejected_step(keys):
    teleop = Teleop(CONFIG, DT)
    for key in keys:
        teleop.press(key)
    run(teleop, 15)
    assert teleop.message == ""
    expected, rough = command_from_keys(set(keys), CONFIG)
    np.testing.assert_allclose(teleop.gait.command, expected, atol=1e-12)
    assert teleop.standing == (not expected.any())
    assert teleop.rough == (rough and expected.any())


def test_releasing_the_key_slows_down_and_stands_still():
    teleop = Teleop(CONFIG, DT)
    teleop.press("W")
    run(teleop, 6)
    teleop.release("W")
    run(teleop, 8)
    assert teleop.standing
    assert not teleop.gait.command.any()
    assert np.ptp(run(teleop, 1), axis=0).max() == 0


# The normal speed takes longer to stop from, because the deceleration is limited.
@pytest.mark.parametrize("mode, longest", [("", 2.3), ("T", 2), ("SHIFT", 1)])
def test_space_stops_the_robot_until_keys_are_released(mode, longest):
    teleop = Teleop(CONFIG, DT)
    if mode:
        teleop.press(mode)
    teleop.press("W")
    run(teleop, 6)
    teleop.press("SPACE")
    run(teleop, longest)
    assert teleop.standing
    teleop.release("SPACE")
    run(teleop, 2)
    assert teleop.standing  # W is still held
    teleop.release("W")
    teleop.press("W")
    run(teleop, 2)
    assert not teleop.standing


def test_shift_while_walking_stops_before_the_gait_changes():
    teleop = Teleop(CONFIG, DT)
    teleop.press("W")
    run(teleop, 6)
    teleop.press("SHIFT")
    run(teleop, 8)
    assert teleop.rough and not teleop.standing and teleop.message == ""
    teleop.release("SHIFT")
    run(teleop, 6)
    assert not teleop.rough and not teleop.standing and teleop.message == ""


@pytest.mark.parametrize("stage", ["step", "swing"])
def test_rejected_step_stops_the_robot_and_shows_why(stage, monkeypatch):
    teleop = Teleop(CONFIG, DT)
    teleop.press("SHIFT")
    teleop.press("W")
    run(teleop, 3)
    if stage == "step":
        monkeypatch.setitem(CONFIG["rough_gait"], "speed", 0.2)  # a stride far out of reach
    else:
        def reject(lean):
            raise GaitError("swing rejected: test")

        monkeypatch.setattr(teleop.gait, "_replan_swing", reject)
    run(teleop, 30)
    assert "rejected" in teleop.message
    assert teleop.standing and teleop.gait.step_done
    assert np.ptp(run(teleop, 1), axis=0).max() == 0  # W is still held
    teleop.release("W")
    assert teleop.message  # stays readable until the next move
    teleop.press("A")
    assert teleop.message == ""


def test_trot_speed_out_of_reach_stops_the_robot_and_shows_why(monkeypatch):
    monkeypatch.setitem(CONFIG["trot_gait"], "speed", 0.5)
    teleop = Teleop(CONFIG, DT)
    teleop.press("W")
    run(teleop, 8)
    assert "rejected" in teleop.message
    assert teleop.standing  # W is still held
    teleop.release("W")
    monkeypatch.setitem(CONFIG["trot_gait"], "speed", SPEED)
    teleop.press("W")
    run(teleop, 3)
    assert teleop.message == "" and not teleop.standing


@pytest.mark.parametrize("seed", range(8))
def test_random_keys_never_make_the_joints_jump(seed):
    random = np.random.default_rng(seed)
    teleop = Teleop(CONFIG, DT)
    angles = [teleop.gait.angles.copy()]
    for _ in range(30):
        for key in random.choice([*MOVES, "SHIFT", "SPACE", "T", "G"], 2, replace=False):
            (teleop.release if key in teleop.keys else teleop.press)(str(key))
        angles.extend(run(teleop, random.uniform(0.1, 2)))
    speed = np.abs(np.diff(angles, axis=0)).max() / DT
    assert speed < CONFIG["servo"]["no_load_speed"]


def test_slow_mode_switches_while_walking_and_survives_a_reset():
    slow = CONFIG["slow_gait"]["speed"]
    teleop = Teleop(CONFIG, DT)
    teleop.press("W")
    run(teleop, 3)
    assert not teleop.slow and teleop.gait.command[0] == pytest.approx(SPEED)
    teleop.press("T")
    teleop.release("T")
    run(teleop, 3)
    assert teleop.slow and teleop.gait.command[0] == pytest.approx(slow)
    assert not teleop.standing and teleop.message == ""
    teleop.reset()
    assert teleop.slow
    teleop.press("T")
    teleop.release("W")
    teleop.press("W")
    run(teleop, 3)
    assert not teleop.slow and teleop.gait.command[0] == pytest.approx(SPEED)


def test_terrain_mode_switches_at_a_step_start_while_walking(monkeypatch):
    teleop = Teleop(CONFIG, DT)
    starts = []
    change = TrotGait.set_terrain
    monkeypatch.setattr(
        TrotGait, "set_terrain", lambda gait, on: (starts.append(gait.step_start), change(gait, on))
    )
    teleop.press("W")
    run(teleop, 3)
    for terrain in (True, False, True):
        teleop.press("G")
        for _ in range(round(1.5 / DT)):
            teleop.update(LEVEL)
            assert not teleop.standing
        assert teleop.gait.terrain == terrain and teleop.message == ""
        assert teleop.mode == ("terrain" if terrain else "normal")
        speed = CONFIG["terrain_gait"]["speed"] if terrain else SPEED
        assert teleop.gait.command[0] == pytest.approx(speed)
    assert starts == [True, True, True]
    teleop.press("T")  # leaves the terrain mode
    run(teleop, 2)
    assert teleop.mode == "slow"
    teleop.press("G")
    teleop.reset()
    assert teleop.mode == "terrain"  # the choice survives a reset
    teleop.release_all()
    teleop.press("SHIFT")
    teleop.press("W")
    run(teleop, 5)
    assert teleop.mode == "rough" and teleop.message == ""
    teleop.release("SHIFT")
    run(teleop, 5)
    assert teleop.mode == "terrain" and teleop.message == ""


TERRAIN_AVERAGE = CONFIG["torque_limits"]["average"]["terrain"]


@pytest.mark.parametrize("key, delay", [("G", 0), ("G", 0.13), ("G", 0.27), ("TG", 0.1)])
def test_switching_to_terrain_and_back_keeps_the_torque_limits(key, delay):
    simulation = Simulation(*load())
    steps = round(1 / simulation.model.opt.timestep)
    simulation.teleop.press("W")
    for name in key[:-1]:
        simulation.teleop.press(name)
    for wait in (2 + delay, 3, 3):
        for _ in range(round(wait * steps)):
            simulation.step()
            assert not simulation.over_budget()
            if simulation.average_limit == TERRAIN_AVERAGE and simulation.samples > steps:
                assert simulation.rms() <= 0.38 * simulation.available  # margin to the 40% limit
        simulation.teleop.press("G")
    assert not simulation.fell and simulation.max_tilt < 8
    assert dict(simulation.status())["State"].startswith("walking")


@pytest.mark.parametrize("scene", ["scene", "slope", "bump"])
def test_the_modes_are_the_same_in_every_scene(scene):
    simulation = Simulation(*load("v1", scene))
    assert dict(simulation.status())["State"] == "standing, normal gait"
    simulation.teleop.press("T")
    assert dict(simulation.status())["State"] == "standing, slow gait"


def test_the_rough_gait_ignores_slow_mode():
    command, rough = command_from_keys({"W", "SHIFT"}, CONFIG, "slow")
    np.testing.assert_allclose(command, [CONFIG["rough_gait"]["speed"], 0, 0])
    assert rough


@pytest.mark.parametrize("keys", [keys for keys in COMBINATIONS if "SHIFT" not in keys], ids="+".join)
def test_every_combination_walks_in_slow_mode(keys):
    teleop = Teleop(CONFIG, DT)
    for key in ("T", *keys):
        teleop.press(key)
    run(teleop, 6)
    assert teleop.message == ""
    np.testing.assert_allclose(teleop.gait.command, command_from_keys(set(keys), CONFIG, "slow")[0], atol=1e-12)


def test_losing_focus_releases_every_key():
    teleop = Teleop(CONFIG, DT)
    for key in (*MOVES, "SHIFT"):
        teleop.press(key)
    teleop.release_all()
    assert not teleop.keys


def test_reset_starts_from_the_standing_pose():
    teleop = Teleop(CONFIG, DT)
    before = teleop.gait.angles.copy()
    teleop.press("W")
    run(teleop, 3)
    teleop.reset()
    assert teleop.standing
    np.testing.assert_array_equal(run(teleop, 1)[-1], before)


def test_simulated_robot_walks_while_the_key_is_held():
    simulation = Simulation(*load())
    steps = round(1 / simulation.model.opt.timestep)
    simulation.teleop.press("W")
    for _ in range(6 * steps):
        simulation.step()
    assert simulation.speed()[0] == pytest.approx(SPEED, rel=0.2)
    simulation.teleop.release("W")
    for _ in range(11 * steps):  # slow down, centre the feet, then fill the speed average
        simulation.step()
    assert simulation.teleop.standing
    assert simulation.speed()[0] < 0.001
    assert simulation.max_tilt < 5
    status = dict(simulation.status())
    assert status["State"] == "standing, normal gait"
    assert {"Speed", "Tilt", "Torque now", "Torque peak"} <= status.keys()
    simulation.reset()
    assert simulation.peak.max() == 0 and abs(simulation.data.qpos[0]) < 0.001


def test_fallen_robot_reports_it_and_reset_recovers():
    simulation = Simulation(*load())
    simulation.data.qpos[3:7] = [np.cos(0.5), np.sin(0.5), 0, 0]  # rolled 57 degrees
    simulation.step()
    assert "fell" in simulation.message()
    simulation.reset()
    assert simulation.message() == ""


@pytest.mark.parametrize("delay", [0, 0.2, 0.4, 0.6])
def test_slowing_down_to_slow_mode_is_not_reported_as_over_budget(delay):
    simulation = Simulation(*load())
    steps = round(1 / simulation.model.opt.timestep)
    simulation.teleop.press("W")
    for _ in range(round((2 + delay) * steps)):
        simulation.step()
    assert simulation.message() == ""
    simulation.teleop.press("T")
    for _ in range(4 * steps):
        simulation.step()
        assert "OVER" not in dict(simulation.status())["Load"]
    assert simulation.average_limit == 0.5 and simulation.message() == ""
    assert not simulation.over_budget()
