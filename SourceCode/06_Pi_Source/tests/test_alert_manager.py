from app.alert_manager import COOLDOWN, NORMAL, SUSPECT, AlertManager


def test_theta_lie_zero_alerts_on_first_window_above_tau():
    manager = AlertManager(tau=0.784, theta_lie=0.0, post_seconds=3.0, cooldown_seconds=30.0)
    assert not manager.update(0.0, 0.50, 5.0).alert
    decision = manager.update(0.83, 0.80, 2.0)
    assert decision.alert and decision.suspect_probability == 0.80
    assert decision.state == COOLDOWN


def test_cooldown_blocks_repeated_alerts_for_tc_seconds():
    manager = AlertManager(tau=0.784, theta_lie=0.0, cooldown_seconds=30.0)
    assert manager.update(10.0, 0.95, 0.0).alert
    assert not manager.update(25.0, 0.99, 0.0).alert
    assert not manager.update(39.9, 0.99, 0.0).alert
    assert manager.update(40.0, 0.99, 0.0).alert


def test_suspicion_cancelled_after_post_seconds_without_lying_posture():
    manager = AlertManager(tau=0.784, theta_lie=60.0, post_seconds=3.0)
    assert manager.update(0.0, 0.90, 10.0).state == SUSPECT
    assert manager.update(2.5, 0.10, 20.0).state == SUSPECT
    assert manager.update(3.5, 0.10, 20.0).state == NORMAL


def test_suspicion_confirmed_when_posture_reaches_theta_lie():
    manager = AlertManager(tau=0.784, theta_lie=60.0, post_seconds=3.0)
    manager.update(0.0, 0.90, 10.0)
    decision = manager.update(1.6, 0.20, 70.0)
    assert decision.alert and decision.suspect_probability == 0.90
