"""Report calculations on small arrays, and nested-CV splits and selection."""

import csv
import json

import numpy as np
import pytest
from scipy import stats
import torch

from spectrome.learning.analysis import metrics
from spectrome.learning.nested_cv import make_inner_splits, make_outer_splits, select_candidate
from spectrome.learning.records import RESULTS

SNAPSHOT = RESULTS / "analysis/loocv-vs-analytical/snapshots/2026-11-15-runs-0-19"


def make_run(final_losses, lowest_loss=0.10):
    """A run with one held-out subject per fold; only its training losses matter."""
    subject_ids = [f"s{index}" for index in range(len(final_losses))]
    return {
        "subjects": dict.fromkeys(subject_ids),
        # Folds in reverse, so that a result in fold order would be wrong.
        "folds": [{"final_loss": loss, "history": [{"train_loss_before_step": value}
                                                   for value in (0.2, lowest_loss, 0.15)],
                   "held_out": [{"subject_id": subject_id}]}
                  for subject_id, loss in reversed(list(zip(subject_ids, final_losses)))],
    }


def test_jump_folds_ended_over_one_percent_above_their_lowest_loss():
    # Rises of 0.9%, 1.1% and 50% above 0.10, and a final loss below every recorded one.
    run = make_run([0.1009, 0.1011, 0.15, 0.09])
    assert metrics.jump_folds(run).tolist() == [False, True, True, False]


def test_paired_difference_can_leave_out_subjects():
    left, right = np.array([0.9, 0.8, 0.7, 0.2]), np.array([0.8, 0.9, 0.5, 0.6])
    everyone = metrics.paired_difference(left, right)
    assert everyone["n"] == 4 and everyone["n_higher"] == 2
    assert everyone["mean"] == pytest.approx(-0.05) and everyone["median"] == pytest.approx(0.0)
    kept = metrics.paired_difference(left, right, keep=np.array([True, True, True, False]))
    assert kept["n"] == 3 and kept["n_higher"] == 2
    assert kept["mean"] == pytest.approx(0.2 / 3)
    assert kept["sd"] == pytest.approx(np.std([0.1, -0.1, 0.2], ddof=1))


def test_frequency_misfit_adds_up_to_one_minus_r():
    generator = torch.Generator().manual_seed(0)
    observed, analytical, learned = (metrics.unit_shape(torch.rand((5, 40), generator=generator,
                                                                   dtype=torch.float64))[None]
                                     for _ in range(3))
    shapes = {"observed": observed, "analytical": analytical, "learned": learned}
    misfit, scores = metrics.frequency_misfit(shapes), metrics.region_scores(shapes)
    for model in ("analytical", "learned"):
        assert misfit[model].sum() == pytest.approx(1 - scores[model].mean().item(), abs=1e-14)


def test_band_misfit_covers_every_bin_and_separates_the_padded_end_bins():
    hz = np.linspace(2, 45, 40)
    analytical = np.full((3, 40), 0.01)
    learned = analytical.copy()
    learned[:, -2:] = 0.02
    rows = {row["band"]: row for row in metrics.band_misfit({"analytical": analytical, "learned": learned}, hz)}
    assert sum(rows[name]["n_bins"] for name, _, _ in metrics.BANDS) == 40
    assert rows["gamma"]["change"] == pytest.approx(0.02) and rows["gamma"]["n_improved"] == 0
    assert rows["above 25 Hz"]["change"] == pytest.approx(0.02)
    assert rows["above 25 Hz, no end bins"]["change"] == pytest.approx(0)
    # An edge belongs to the higher band.
    assert metrics.band_masks([3.9, 4.0])["theta"].tolist() == [False, True]


def test_filter_phase_ignores_whole_turns():
    # The learned phase starts just past +pi, so plain unwrapping would leave it a turn too high.
    analytical = np.exp(-1j * np.linspace(0, 2, 40))[None].repeat(3, axis=0)
    phase = np.linspace(-3.3, -2, 40)
    shape = metrics.filter_shape(np.exp(1j * phase)[None].repeat(3, axis=0), analytical)
    np.testing.assert_allclose(shape["phase"], phase)


def test_harmonic_energy_uses_the_complex_response_and_excludes_the_constant():
    x = np.linspace(0, 1, 40)
    response = 2 + 3j + np.cos(3 * np.pi * x) + 2j * np.cos(12 * np.pi * x)
    expected = np.zeros(39)
    expected[2], expected[11] = 0.2, 0.8
    np.testing.assert_allclose(metrics.harmonic_energy(response), expected, atol=1e-14)
    np.testing.assert_allclose(metrics.harmonic_energy(response * np.exp(0.8j)), expected, atol=1e-14)
    np.testing.assert_array_equal(metrics.harmonic_energy(np.full(40, 2 + 3j)), np.zeros(39))


def test_paired_fisher_z_matches_scipy_and_refuses_undefined_tests():
    actual = metrics.paired_fisher_z([0.1, 0.2, 0.3], [0.0, 0.0, 0.0])
    expected = stats.ttest_rel(np.arctanh([0.1, 0.2, 0.3]), np.zeros(3))
    assert actual["df"] == 2 and actual["t"] == pytest.approx(expected.statistic)
    interval = expected.confidence_interval(0.95)
    assert (actual["ci95_low_z"], actual["ci95_high_z"]) == pytest.approx((interval.low, interval.high))
    for left, right in (([1.0, 0.2], [0.0, 0.0]), ([0.2, 0.2], [0.1, 0.1])):
        with np.errstate(divide="ignore"), pytest.raises(ValueError, match="Fisher z"):
            metrics.paired_fisher_z(left, right)


def test_fisher_z_and_bonferroni_reproduce_the_november_snapshot():
    family = json.loads((SNAPSHOT / "family.json").read_text())
    comparisons = {row["run_id"]: row for row in read_csv(SNAPSHOT / "comparisons.csv")}
    run_ids = {row["old_id"]: row["run"] for row in read_csv(RESULTS / "runs.csv")}
    tests = []
    for old_id in family["run_ids"]:
        rows = {row["subject_id"]: row for row in read_csv(RESULTS / run_ids[old_id] / "tables/subject_scores.csv")}
        learned, analytical = ([float(rows[subject_id][f"{model}_correlation"]) for subject_id in family["subject_ids"]]
                               for model in ("learned", "analytical"))
        tests.append(metrics.paired_fisher_z(learned, analytical))
    adjusted = metrics.bonferroni([test["p"] for test in tests])
    assert len(tests) == family["family_size"] == 20
    for old_id, test, p_adjusted in zip(family["run_ids"], tests, adjusted):
        saved = comparisons[old_id]
        for name, value in (("mean_difference_z", test["mean_z"]), ("sd_difference_z", test["sd_z"]),
                            ("ci95_low_z", test["ci95_low_z"]), ("ci95_high_z", test["ci95_high_z"]),
                            ("t_statistic", test["t"]), ("p_raw", test["p"]), ("p_bonferroni", p_adjusted)):
            assert value == pytest.approx(float(saved[name]), rel=1e-9), (old_id, name)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_split_memberships_are_deterministic_and_partition_subjects():
    ids = [f"s{index}" for index in range(9)]
    protocol = {"outer_strategy": "grouped_kfold", "outer_folds": 4, "split_seed": 11}
    outer = make_outer_splits(ids, protocol)
    assert outer == make_outer_splits(ids, protocol)
    assert sorted(value for fold in outer for value in fold["test_subject_ids"]) == ids
    for fold in outer:
        training = set(fold["training_subject_ids"])
        assert training == set(ids) - set(fold["test_subject_ids"])
        inner = make_inner_splits(fold["training_subject_ids"], 3, 19)
        assert sorted(value for item in inner for value in item["validation_subject_ids"]) == sorted(training)
        for item in inner:
            assert set(item["training_subject_ids"]) == training - set(item["validation_subject_ids"])
    with pytest.raises(ValueError):
        make_inner_splits(["a", "b", "c"], 5, 7)


def test_candidate_selection_pools_subjects_and_keeps_the_first_on_a_tie():
    # Fold means with unequal fold sizes would favor "second":
    # first=(0.9+0.2)/2, second=(0.6+0.6)/2. Pooled subject means favor "first".
    scores = {"first": {"a": 0.9, "b": 0.9, "c": 0.2}, "second": {"a": 0.6, "b": 0.6, "c": 0.6}}
    selected, means = select_candidate(scores, ["a", "b", "c"])
    assert selected == "first"
    assert means == pytest.approx({"first": 2.0 / 3.0, "second": 0.6})
    tied = {"first": scores["second"], "second": scores["second"]}
    assert select_candidate(tied, ["a", "b", "c"])[0] == "first"
