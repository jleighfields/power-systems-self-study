"""Tests for powersys.phasor."""

import numpy as np

from powersys.phasor import abc_to_012, polar, seq_to_abc


def test_polar_roundtrip() -> None:
    z = polar(2.0, -30.0)
    assert np.isclose(abs(z), 2.0)
    assert np.isclose(np.degrees(np.angle(z)), -30.0)


def test_symmetrical_components_roundtrip() -> None:
    v = np.array([polar(1.0, 0), polar(0.8, -110), polar(1.1, 125)])
    assert np.allclose(seq_to_abc(abc_to_012(v)), v)
    balanced = np.array([polar(1.0, 0), polar(1.0, -120), polar(1.0, 120)])
    assert np.allclose(abc_to_012(balanced), [0, 1, 0], atol=1e-12)
