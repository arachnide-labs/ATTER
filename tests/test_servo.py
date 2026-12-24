import numpy as np
import pytest

from servo_test import summarise, try_run
from walk import Result, ServoLink, highest_average, load, set_servos, torque_ok, walk


def test_link_holds_each_target_and_delivers_it_one_period_late():
    link = ServoLink([0.0], rate=100, dt=0.002)  # 5 samples per command
    received = [float(link([float(i)])[0]) for i in range(1, 21)]
    # Sampled at 1, 6, 11, 16; each arrives five samples later.
    assert received == [0] * 5 + [1] * 5 + [6] * 5 + [11] * 5


def test_link_rejects_a_rate_that_does_not_fit_the_time_step():
    with pytest.raises(ValueError, match="whole number"):
        ServoLink([0.0], rate=300, dt=0.002)


def test_configured_gains_leave_the_model_unchanged():
    config, model = load()
    before = [a.copy() for a in (model.actuator_gainprm, model.actuator_biasprm, model.actuator_forcerange)]
    set_servos(model, config, config["servo"]["kp"], 1.0)
    after = (model.actuator_gainprm, model.actuator_biasprm, model.actuator_forcerange)
    for a, b in zip(before, after):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_softer_servo_keeps_its_damping_ratio():
    config, model = load()
    damping = config["servo"]["stall_torque"] / config["servo"]["no_load_speed"]
    ratios = []
    for kp in (2, 3, 5):
        set_servos(model, config, kp, 0.8)
        ratios.append((damping - model.actuator_biasprm[0, 2]) / np.sqrt(kp))
    np.testing.assert_allclose(ratios, ratios[0])
    np.testing.assert_allclose(model.actuator_forcerange[0], [-0.1728, 0.1728])


def test_weak_servo_never_exceeds_its_torque():
    config, model = load()
    set_servos(model, config, 5, 0.6)
    result = walk(config, model, [0.12, 0, 0], 2, "trot", servo_rate=50)
    assert result.torque.max() <= 0.6 * config["servo"]["stall_torque"] + 1e-9
    assert result.available == pytest.approx(0.6 * config["servo"]["stall_torque"])
    assert result.stall_run.max() > 0


def test_a_mode_fails_with_the_reason():
    good = dict(peak=0.1, rms=0.3, average=0.4, stall=0, tilt=2, progress=0.9,
                fell=False, rejected=False, torque_ok=True, arrived=True)
    assert summarise({"forward": good})["passed"]
    worst = summarise({"forward": good, "turn": good | {"torque_ok": False, "peak": 0.2}})
    assert not worst["passed"] and worst["reasons"] == "turn torque" and worst["peak"] == 0.2
    assert summarise({"forward": good | {"fell": True}})["reasons"] == "forward fell"


def test_ideal_servos_pass():
    assert try_run(("slow", "forward", 0, 5, 1.0))["torque_ok"]


def test_standard_command_rate_is_50_hz_and_used_by_default():
    config, model = load()
    assert config["servo"]["command_rate"] == 50 and config["servo"]["kp"] == 5
    default, held, ideal = (walk(config, model, [0.12, 0, 0], 1.5, "trot", servo_rate=r) for r in (None, 50, 0))
    np.testing.assert_array_equal(default.torque, held.torque)
    assert not np.allclose(default.torque, ideal.torque)


def test_highest_average_finds_the_worst_window():
    values = np.array([[0, 1], [0, 1], [3, 1], [3, 1], [0, 1]], dtype=float)
    np.testing.assert_allclose(highest_average(values, 2), [3, 1])
    np.testing.assert_allclose(highest_average(values, 4), [1.5, 1])


@pytest.mark.parametrize(
    "mode, torque, rms, average, stall, ok",
    [
        ("trot", 1.0, 0.40, 0.50, 0.05, True), ("trot", 1.0, 0.41, 0.50, 0.05, False),
        ("trot", 1.0, 0.40, 0.51, 0.05, False), ("slow", 1.0, 0.40, 0.51, 0.05, False),
        ("terrain", 1.0, 0.40, 0.70, 0.05, True), ("rough", 1.0, 0.40, 0.71, 0.05, False),
        ("rough", 1.0, 0.40, 0.70, 0.05, True), ("rough", 1.0, 0.40, 0.70, 0.052, False),
        # Weakened servos: the same limits for every mode.
        ("trot", 0.8, 0.50, 0.80, 0.05, True), ("rough", 0.8, 0.50, 0.80, 0.05, True),
        ("trot", 0.8, 0.51, 0.80, 0.05, False), ("rough", 0.8, 0.50, 0.81, 0.05, False),
        ("terrain", 0.8, 0.50, 0.80, 0.052, False),
    ],
)
def test_torque_limits_are_shares_of_the_available_torque(mode, torque, rms, average, stall, ok):
    config, _ = load()
    available = torque * config["servo"]["stall_torque"]
    # The peak is at stall in every case: it is no criterion.
    values = (np.full((4, 3), v) for v in (available, rms * available, average * available, stall))
    result = Result(np.zeros(3), np.zeros(3), 0.0, *values, available, False)
    assert torque_ok(config, mode, result) is ok


def test_weak_servo_limits_allow_no_more_rms_torque_than_full_servos():
    limits = load()[0]["torque_limits"]
    assert 0.8 * limits["weak_servo"]["rms"] <= limits["rms"] + 1e-9
