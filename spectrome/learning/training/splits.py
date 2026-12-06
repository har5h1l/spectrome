"""Subject splits for LOOCV and nested cross-validation."""

import numpy as np

from ..data.helpers import validate_training_cache
from .settings import normalize_candidates, validate_nested_settings


def _subject_ids(subject_ids):
    values = list(subject_ids)
    if len(values) < 2 or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("At least two nonempty subject IDs are required")
    if len(values) != len(set(values)):
        raise ValueError("Subject IDs must be unique")
    return values


def inner_split_seed(split_seed, outer_fold):
    """Derive an inner-split seed without consuming training random state."""
    return int(np.random.SeedSequence([split_seed, outer_fold]).generate_state(1)[0])


def make_outer_splits(subject_ids, *, strategy="leave_one_subject_out",
                      n_splits=None, seed=7):
    """Return realized leave-one-out or shuffled grouped outer memberships."""
    ids = _subject_ids(subject_ids)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("split seed must be an integer")
    if strategy in {"leave_one_out", "leave_one_subject_out"}:
        if n_splits not in (None, len(ids)):
            raise ValueError("Leave-one-subject-out has one outer fold per subject")
        tests = [[subject_id] for subject_id in ids]
        strategy = "leave_one_subject_out"
    elif strategy in {"kfold", "grouped_kfold"}:
        if isinstance(n_splits, bool) or not isinstance(n_splits, int):
            raise ValueError("Grouped outer evaluation requires an integer n_splits")
        if n_splits < 2 or n_splits >= len(ids):
            raise ValueError("n_splits must be at least 2 and less than the subject count")
        permutation = np.random.default_rng(seed).permutation(len(ids))
        groups = np.array_split(permutation, n_splits)
        tests = [{ids[index] for index in group.tolist()} for group in groups]
        # Keep the source cohort order in each realized membership record.
        tests = [[subject_id for subject_id in ids if subject_id in group]
                 for group in tests]
        strategy = "grouped_kfold"
    else:
        raise ValueError("strategy must be leave_one_subject_out or grouped_kfold")

    result = []
    seen = set()
    all_ids = set(ids)
    for index, test_ids in enumerate(tests, start=1):
        train_ids = [subject_id for subject_id in ids if subject_id not in test_ids]
        if set(train_ids) & set(test_ids) or set(train_ids) | set(test_ids) != all_ids:
            raise RuntimeError("Generated outer split does not partition the cohort")
        if seen.intersection(test_ids):
            raise RuntimeError("Generated outer test memberships overlap")
        seen.update(test_ids)
        result.append({
            "outer_fold": index,
            "strategy": strategy,
            "training_subject_ids": train_ids,
            "test_subject_ids": list(test_ids),
        })
    if seen != all_ids:
        raise RuntimeError("Generated outer test memberships do not cover the cohort")
    return result


def make_inner_splits(subject_ids, *, n_splits=5, seed=7):
    """Partition outer-training IDs into shuffled, balanced inner folds.

    This function does not lower ``n_splits`` when the requested count is not
    possible. Every returned validation subject occurs exactly once.
    """
    ids = _subject_ids(subject_ids)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("split seed must be an integer")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int):
        raise ValueError("n_splits must be an integer")
    if n_splits < 2 or n_splits > len(ids):
        raise ValueError("n_splits must be at least 2 and no greater than the subject count")
    permutation = np.random.default_rng(seed).permutation(len(ids))
    groups = np.array_split(permutation, n_splits)
    validation_groups = [
        {ids[index] for index in group.tolist()} for group in groups
    ]
    result = []
    seen = set()
    all_ids = set(ids)
    for index, validation_set in enumerate(validation_groups, start=1):
        validation_ids = [subject_id for subject_id in ids if subject_id in validation_set]
        training_ids = [subject_id for subject_id in ids if subject_id not in validation_set]
        if set(training_ids) & set(validation_ids) or set(training_ids) | set(validation_ids) != all_ids:
            raise RuntimeError("Generated inner split does not partition outer training subjects")
        if not validation_ids or seen.intersection(validation_ids):
            raise RuntimeError("Generated inner validation memberships are empty or overlap")
        seen.update(validation_ids)
        result.append({
            "inner_fold": index,
            "training_subject_ids": training_ids,
            "validation_subject_ids": validation_ids,
        })
    if seen != all_ids:
        raise RuntimeError("Generated inner validation memberships do not cover the outer training set")
    return result


def prepare_nested_evaluation(cache, protocol, candidate_execution_order=None):
    """Check all inputs and realize every split before the first model fit."""
    validate_nested_settings(protocol)
    validate_training_cache(cache)
    subject_ids = [subject["subject_id"] for subject in cache["subjects"]]
    if len(subject_ids) < 3 or len(set(subject_ids)) != len(subject_ids):
        raise ValueError("Nested evaluation requires at least three subjects with unique IDs")
    candidates = normalize_candidates(protocol["candidates"], protocol["training_seed"])
    candidate_ids = [candidate["candidate_id"] for candidate in candidates]
    execution_order = candidate_execution_order or candidate_ids
    if len(execution_order) != len(set(execution_order)) or set(execution_order) != set(candidate_ids):
        raise ValueError("candidate_execution_order must contain every candidate exactly once")
    split_seed = protocol["split_seed"]
    outer_strategy = protocol["outer_strategy"]
    outer_folds = protocol.get("outer_folds")
    inner_folds = protocol["inner_folds"]
    splits = make_outer_splits(
        subject_ids, strategy=outer_strategy, n_splits=outer_folds, seed=split_seed
    )
    inner_splits_by_outer = {
        outer["outer_fold"]: make_inner_splits(
            outer["training_subject_ids"], n_splits=inner_folds,
            seed=inner_split_seed(split_seed, outer["outer_fold"]),
        ) for outer in splits
    }
    return candidates, execution_order, splits, inner_splits_by_outer
