"""Subject splits, candidate selection, and the paired Fisher-z test."""

import numpy as np
import pytest
from scipy import stats

from spectrome.learning.analysis.statistics import paired_fisher_z_test
from spectrome.learning.training.nested_cv import select_candidate
from spectrome.learning.training.splits import make_inner_splits, make_outer_splits


def test_split_memberships_are_deterministic_and_partition_subjects():
    ids = [f"s{index}" for index in range(9)]
    first = make_outer_splits(ids, strategy="grouped_kfold", n_splits=4, seed=11)
    second = make_outer_splits(ids, strategy="grouped_kfold", n_splits=4, seed=11)
    assert first == second
    assert {value for fold in first for value in fold["test_subject_ids"]} == set(ids)
    assert sum(len(fold["test_subject_ids"]) for fold in first) == len(ids)
    for fold in first:
        assert not set(fold["training_subject_ids"]) & set(fold["test_subject_ids"])
        inner = make_inner_splits(fold["training_subject_ids"], n_splits=3, seed=19)
        assert {value for item in inner for value in item["validation_subject_ids"]} == set(
            fold["training_subject_ids"]
        )
        for item in inner:
            assert not set(item["training_subject_ids"]) & set(item["validation_subject_ids"])
            assert set(item["training_subject_ids"]) | set(item["validation_subject_ids"]) == set(
                fold["training_subject_ids"]
            )
    with pytest.raises(ValueError, match="no greater"):
        make_inner_splits(["a", "b", "c"], n_splits=5, seed=7)


def test_candidate_selection_uses_pooled_subject_scores_and_declared_tie_rule():
    candidates = [
        {"candidate_id": "first"},
        {"candidate_id": "second"},
    ]
    # A fold-mean comparison with unequal fold sizes would favor "second":
    # first=(0.9+0.2)/2, second=(0.6+0.6)/2. Pooled subject means favor first.
    scores = {
        "first": {"a": 0.9, "b": 0.9, "c": 0.2},
        "second": {"a": 0.6, "b": 0.6, "c": 0.6},
    }
    selected, means = select_candidate(candidates, scores, ["a", "b", "c"])
    assert selected == "first"
    assert means["first"] == pytest.approx(2.0 / 3.0)
    assert means["second"] == pytest.approx(0.6)
    selected, _ = select_candidate(candidates, {"first": scores["second"],
                                                "second": scores["second"]}, ["a", "b", "c"])
    assert selected == "first"


def test_paired_fisher_z_test_matches_scipy_and_aligns_by_id():
    left = [{"subject_id": "c", "r": 0.3}, {"subject_id": "a", "r": 0.1},
            {"subject_id": "b", "r": 0.2}]
    right = [{"subject_id": "b", "r": 0.0}, {"subject_id": "c", "r": 0.0},
             {"subject_id": "a", "r": 0.0}]
    actual = paired_fisher_z_test(left, right, left_label="model", right_label="control",
                                  contrast="model_vs_control")
    expected = stats.ttest_rel(np.arctanh([0.1, 0.2, 0.3]), np.zeros(3))
    assert actual["n_subject_pairs"] == 3
    assert actual["degrees_of_freedom"] == 2
    assert actual["t_statistic"] == pytest.approx(expected.statistic)
    assert actual["p_value_unadjusted"] == pytest.approx(expected.pvalue)
    assert [row["subject_id"] for row in actual["subject_rows"]] == ["a", "b", "c"]
    reversed_result = paired_fisher_z_test(list(reversed(left)), list(reversed(right)),
                                           left_label="model", right_label="control",
                                           contrast="model_vs_control")
    assert reversed_result["t_statistic"] == actual["t_statistic"]
    assert reversed_result["subject_rows"] == actual["subject_rows"]
    with pytest.raises(ValueError, match="exactly the expected"):
        paired_fisher_z_test(left, right[:-1], left_label="model", right_label="control",
                             contrast="bad")
    with pytest.raises(ValueError, match="strictly between"):
        paired_fisher_z_test({"a": 1.0, "b": 0.2}, {"a": 0.0, "b": 0.0},
                             left_label="model", right_label="control", contrast="bad")
    degenerate = paired_fisher_z_test({"a": 0.2, "b": 0.2}, {"a": 0.1, "b": 0.1},
                                      left_label="model", right_label="control", contrast="same")
    assert degenerate["status"] == "degenerate_zero_variance"
    assert degenerate["p_value_unadjusted"] is None
    with pytest.raises(ValueError, match="distinct nonempty"):
        paired_fisher_z_test({"a": 0.2, "b": 0.3}, {"a": 0.1, "b": 0.2},
                             left_label="run", right_label="run", contrast="ambiguous")
