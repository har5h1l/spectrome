"""Harmonic diagnostics distinguish known complex modes around the PE cap."""

import numpy as np

from spectrome.learning.analysis.filter_shape import harmonic_energy


def test_harmonic_energy_uses_complex_response_and_excludes_dc():
    x = np.linspace(0, 1, 40)
    response = 2 + 3j + np.cos(3 * np.pi * x) + 2j * np.cos(12 * np.pi * x)
    expected = np.zeros(39)
    expected[2] = 0.2
    expected[11] = 0.8
    np.testing.assert_allclose(harmonic_energy(response), expected, atol=1e-14)
    np.testing.assert_allclose(harmonic_energy(response * np.exp(1j * 0.8)), expected, atol=1e-14)
    np.testing.assert_array_equal(harmonic_energy(np.full(40, 2 + 3j)), np.zeros(39))
