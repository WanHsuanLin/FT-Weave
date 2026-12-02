"""The TMR preparation success probability (appendix B)."""

import numpy as np
import pytest

from src.ds.device_state_star import convert_logical_angle_to_physical_angle
from src.star.simulation import calculate_success_rate

PREFACTOR = {9: 0.7872, 13: 0.6636}


@pytest.mark.parametrize("d", [9, 13])
def test_success_rate_uses_half_angle(d):
    """The ideal factor is sin^{2k}(phi/2) + cos^{2k}(phi/2) for the physical
    angle phi in the convention Rz(phi) = exp(-i phi Z / 2)."""
    k = d // 2
    for angle in (1e-4, 2.92e-3, 5e-2, 0.2, np.pi / 4):
        phi = convert_logical_angle_to_physical_angle(angle, d)
        ideal = np.sin(phi / 2) ** (2 * k) + np.cos(phi / 2) ** (2 * k)
        assert calculate_success_rate(angle, d) == pytest.approx(PREFACTOR[d] * ideal)


@pytest.mark.parametrize("d", [9, 13])
def test_success_rate_decreases_with_angle(d):
    angles = np.linspace(1e-4, np.pi / 4, 200)
    rates = [calculate_success_rate(a, d) for a in angles]
    assert all(a > b for a, b in zip(rates, rates[1:]))
