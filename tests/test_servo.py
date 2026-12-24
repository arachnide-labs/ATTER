import numpy as np
import pytest

from servo_test import set_servos, summarise, try_run
from walk import ServoLink, load, walk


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
    assert result.at_stall.max() > 0


def test_a_mode_fails_with_the_reason():
    good = dict(peak=0.1, rms=0.05, over=0, stall=0, tilt=2, progress=0.9,
                fell=False, rejected=False, torque_ok=True, arrived=True)
    assert summarise({"forward": good})["passed"]
    worst = summarise({"forward": good, "turn": good | {"torque_ok": False, "peak": 0.2}})
    assert not worst["passed"] and worst["reasons"] == "turn torque" and worst["peak"] == 0.2
    assert summarise({"forward": good | {"fell": True}})["reasons"] == "forward fell"


def test_ideal_servos_pass():
    assert try_run(("slow", "forward", None, 5, 1.0))["torque_ok"]
