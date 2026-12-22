import numpy as np
import torch

from spectrome.learning.analysis.band_error import (
    band_index, band_rows, frequency_error, high_frequency_row,
)
from spectrome.learning.spectra import spectral_correlation


def test_frequency_error_adds_up_to_one_minus_r():
    generator = torch.Generator().manual_seed(0)
    shape = (5, 40)
    prediction = torch.complex(torch.rand(shape, generator=generator, dtype=torch.float64),
                               torch.rand(shape, generator=generator, dtype=torch.float64))
    target = torch.rand(shape, generator=generator, dtype=torch.float64) + 0.1
    e = frequency_error(prediction, target)
    assert e.shape == shape and (e >= 0).all()
    r = spectral_correlation(prediction, target)
    assert torch.isclose(e.sum(dim=-1).mean(), 1 - r, atol=1e-14)


def test_band_edges_go_to_the_higher_band():
    assert band_index([2.0, 3.9, 4.0, 8.0, 12.9, 13.0, 30.0, 45.0]) == [
        "delta", "delta", "theta", "alpha", "alpha", "beta", "gamma", "gamma"]


def test_band_rows_split_totals():
    frequencies = np.linspace(2, 45, 40)
    analytical = np.full((3, 40), 0.01)
    learned = analytical.copy()
    learned[:, frequencies >= 30] = 0.005
    rows = band_rows("x", {"frequencies_hz": frequencies, "analytical": analytical,
                           "learned": learned})
    assert sum(row["n_bins"] for row in rows) == 40
    assert np.isclose(sum(row["analytical_share"] for row in rows), 1)
    gamma = next(row for row in rows if row["band"] == "gamma")
    assert np.isclose(gamma["share_of_total_reduction"], 1)
    assert gamma["n_subjects_improved"] == 3


def test_high_frequency_row_separates_the_padded_end_bins():
    frequencies = np.linspace(2, 45, 40)
    analytical = np.full((3, 40), 0.01)
    learned = analytical.copy()
    learned[:, -2:] = 0.02
    row = high_frequency_row("x", {"frequencies_hz": frequencies, "analytical": analytical,
                                   "learned": learned})
    n_high = int((frequencies > 25).sum())
    assert np.isclose(row["analytical_error_above_25hz"], 0.01 * n_high)
    assert np.isclose(row["learned_error_above_25hz"], 0.01 * n_high + 0.02)
    assert np.isclose(row["learned_error_above_25hz_without_end_bins"], 0.01 * (n_high - 2))
    assert row["n_improved_above_25hz"] == 0
