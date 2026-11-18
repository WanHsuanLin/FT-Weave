"""Transport-model selection for logical-patch movement latency."""

import math

import pytest

from src.ds import get_transport_model, move_duration, set_transport_model


@pytest.fixture(autouse=True)
def _restore_linear():
    yield
    set_transport_model("linear")


def test_linear_is_default_and_manhattan():
    assert get_transport_model()["model"] == "linear"
    assert move_duration(0, 0, 3, 2) == 2.5
    assert move_duration(1, 1, 1, 1) == 0


def test_kinematic_default_one_ms_cycle():
    p = set_transport_model("kinematic", code_distance=9)
    # 9 sites x 12 um pitch, a = 5500 m/s^2 -> one-step ramp of 2*sqrt(L/a).
    step = 2 * math.sqrt(108e-6 / 5500)
    assert p["one_step_leg_s"] == pytest.approx(step)
    assert p["qec_cycle_s"] == 1e-3
    assert move_duration(0, 0, 1, 0) == pytest.approx((step + 30e-6) / 1e-3)
    assert move_duration(0, 0, 4, 0) == pytest.approx((2 * step + 30e-6) / 1e-3)
    # Horizontal-then-vertical: two ramps, one pickup/drop-off.
    assert move_duration(0, 0, 4, 9) == pytest.approx((5 * step + 30e-6) / 1e-3)
    assert move_duration(2, 2, 2, 2) == 0.0


def test_kinematic_calibrated_cycle():
    p = set_transport_model("kinematic", code_distance=9, qec_cycle_s=None)
    assert p["qec_cycle_s"] == pytest.approx(2 * p["one_step_leg_s"])
    assert move_duration(0, 0, 1, 0) == pytest.approx(0.5 + 30e-6 / p["qec_cycle_s"])


def test_invalid_model():
    with pytest.raises(ValueError):
        set_transport_model("kinematic")
    with pytest.raises(ValueError):
        set_transport_model("teleport")


def test_free_transport_is_negligible():
    try:
        set_transport_model("free")
        assert move_duration(0, 0, 0, 0) == 0.0
        assert 0 < move_duration(0, 0, 9, 9) < 1e-6
    finally:
        set_transport_model("linear")
