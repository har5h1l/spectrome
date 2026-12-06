"""Verify saved nested cross-validation runs and their summaries."""

import hashlib
import json
import math
from pathlib import Path

import torch

from spectrome.filters import build_filters

from ..data.data import prepare_spectral_subject
from ..paths import resolve_cache_path
from ..data.helpers import validate_training_cache
from ..spectra import SCORING_ID, evaluate_filter
from ..training.records import load_checkpoint
from .loading import artifact_path
from ..training.splits import inner_split_seed, make_inner_splits, make_outer_splits


@torch.no_grad()
def load_nested_run(run_dir, config=None, *, require_complete=False):
    """Verify protocol, files, checkpoints, predictions, and reported metrics.

    Queue completion and analysis use this same read-only gate. Analysis may
    run while config status is ``analyzing``; results must already be complete.
    """
    run_dir = Path(run_dir).resolve()
    if config is None:
        config = json.loads((run_dir / "config.json").read_text())
    if (config.get("evaluation") != "nested_cross_validation"
            or config.get("format_version") != 1):
        raise ValueError("Unsupported nested run configuration")
    allowed_statuses = {"complete"} if require_complete else {"analyzing", "complete"}
    if config.get("status") not in allowed_statuses:
        raise ValueError("Nested run configuration is not complete or ready for analysis")
    cache_path = resolve_cache_path(run_dir, config["cache_path"])
    if not cache_path.is_file():
        raise ValueError(f"Missing nested run cache: {config['cache_path']}")
    results_path = artifact_path(run_dir, config.get("results_path", "nested_results.json"))
    if hashlib.sha256(cache_path.read_bytes()).hexdigest() != config.get("cache_sha256"):
        raise ValueError("Nested run cache hash differs from config.json")
    cache = load_checkpoint(cache_path)
    validate_training_cache(cache)
    results = json.loads(results_path.read_text())
    if results.get("status") != "complete":
        raise ValueError("Nested results are not complete")
    validate_nested_results(results)
    validate_nested_protocol(results, config["protocol"])
    if (results.get("cache_sha256") != config.get("cache_sha256")
            or results.get("source_sha256") != config.get("source_sha256")
            or results.get("preprocessing_id") != cache.get("preprocessing_id")
            or results.get("forward_sha256") != cache.get("forward_sha256")
            or config.get("forward_sha256") != cache.get("forward_sha256")
            or results.get("scoring_id") != SCORING_ID
            or results.get("frequencies_hz") != cache["frequencies_hz"].tolist()
            or results.get("subject_ids") != [s["subject_id"] for s in cache["subjects"]]
            or config.get("subject_ids") != results["subject_ids"]):
        raise ValueError("Nested results, config, and cache provenance do not match")
    prepared = {
        subject["subject_id"]: prepare_spectral_subject(subject)
        for subject in cache["subjects"]
    }
    verified_rows = []
    for outer in results["outer_folds"]:
        checkpoint = load_checkpoint(artifact_path(run_dir, outer["checkpoint_path"]))
        predictions = load_checkpoint(artifact_path(run_dir, outer["prediction_path"]))
        expected_checkpoint = {
            "format_version": 1,
            "evaluation": "nested_cross_validation",
            "outer_fold": outer["outer_fold"],
            "selected_candidate_id": outer["selected_candidate_id"],
            "model_config": outer["outer_refit"]["model_config"],
            "training_config": outer["outer_refit"]["training_config"],
            "training_subject_ids": outer["training_subject_ids"],
            "test_subject_ids": outer["test_subject_ids"],
            "inner_splits": outer["inner_splits"],
            "cache_sha256": results["cache_sha256"],
            "forward_sha256": results["forward_sha256"],
            "source_sha256": results["source_sha256"],
        }
        if any(checkpoint.get(key) != value for key, value in expected_checkpoint.items()):
            raise ValueError("Nested checkpoint settings or provenance differ from the selected refit")
        if (predictions.get("outer_fold") != outer["outer_fold"]
                or predictions.get("selected_candidate_id") != outer["selected_candidate_id"]
                or set(predictions.get("subject_predictions", {})) != set(outer["test_subject_ids"])):
            raise ValueError("Saved outer predictions do not match the test fold")
        model = build_filters(checkpoint["model_config"], cache["omega"])
        model.load_checkpoint_state_dict(checkpoint["state_dict"])
        replayed = evaluate_filter(
            model, [prepared[value] for value in outer["test_subject_ids"]], cache["omega"]
        )
        replay_by_id = {row["subject_id"]: row for row in replayed}
        for row in outer["outer_subject_records"]:
            subject_id = row["subject_id"]
            replay = replay_by_id[subject_id]
            saved = predictions["subject_predictions"][subject_id]
            for name in ("learned_prediction", "analytical_prediction", "Fe_graph"):
                expected = replay[name]
                actual = saved.get(name)
                if (not torch.is_tensor(actual) or actual.shape != expected.shape
                        or not torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)):
                    raise ValueError(f"{subject_id}: checkpoint replay differs for {name}")
            scores = {
                "analytical_r": replay["analytical_correlation"],
                "learned_r": replay["learned_correlation"],
                "raw_r_difference": replay["correlation_difference"],
            }
            if any(not math.isclose(row[key], value, abs_tol=1e-12, rel_tol=1e-12)
                   for key, value in scores.items()):
                raise ValueError(f"{subject_id}: recomputed nested scores differ from saved results")
            verified_rows.append({
                **row, **scores,
                "n_regions": int(prepared[subject_id]["empirical_meg"].shape[0]),
            })

    summary = summarize_outer_scores(
        verified_rows, [candidate["candidate_id"] for candidate in results["candidates"]]
    )
    validate_outer_summary(results["outer_summary"], summary)
    # Use the validated stored scores for exact statistical reconstruction;
    # checkpoint replay can introduce harmless floating-point rounding.
    saved_rows = [row for outer in results["outer_folds"] for row in outer["outer_subject_records"]]
    from .statistics import paired_fisher_z_test

    expected_statistics = []
    if "selected_mlp_vs_analytical" in results["protocol"]["declared_comparisons"]:
        expected_statistics.append(paired_fisher_z_test(
            {row["subject_id"]: row["learned_r"] for row in saved_rows},
            {row["subject_id"]: row["analytical_r"] for row in saved_rows},
            left_label="nested_selected_mlp", right_label="analytical",
            contrast="selected_mlp_vs_analytical", expected_subject_ids=results["subject_ids"],
            provenance={
                "cache_sha256": results["cache_sha256"],
                "preprocessing_id": results["preprocessing_id"],
                "forward_sha256": results["forward_sha256"],
                "scoring_id": SCORING_ID,
            },
        ))
    if not _matching_statistics(results.get("statistics"), expected_statistics):
        raise ValueError("Saved nested statistics differ from the validated subject scores")
    return results, verified_rows


def validate_nested_protocol(results, requested):
    """Bind realized evaluation metadata to the requested run configuration."""
    recorded = results["protocol"]
    expected_splits = make_outer_splits(
        results["subject_ids"], strategy=requested["outer_strategy"],
        n_splits=requested.get("outer_folds"), seed=requested["split_seed"],
    )
    expected = {
        "outer_strategy": expected_splits[0]["strategy"],
        "outer_folds": len(expected_splits),
        "outer_membership": expected_splits,
        "inner_folds": requested["inner_folds"],
        "split_seed": requested["split_seed"],
        "training_seed": requested["training_seed"],
        "declared_comparisons": requested.get("declared_comparisons", []),
        "candidate_execution_order": requested.get("candidate_execution_order") or [
            candidate["candidate_id"] for candidate in requested["candidates"]
        ],
    }
    if (results["candidates"] != requested["candidates"]
            or any(recorded.get(key) != value for key, value in expected.items())):
        raise ValueError("Nested result protocol differs from the requested configuration")


def validate_nested_results(results):
    """Validate complete memberships, selection, refit settings, and metrics."""
    if results.get("format_version") != 1 or results.get("evaluation") != "nested_cross_validation":
        raise ValueError("Unsupported nested-result format")
    subject_ids = results.get("subject_ids")
    if not isinstance(subject_ids, list) or len(subject_ids) < 3:
        raise ValueError("Nested results require at least three subject IDs")
    if any(not isinstance(value, str) or not value for value in subject_ids):
        raise ValueError("Nested subject IDs must be nonempty strings")
    if len(set(subject_ids)) != len(subject_ids):
        raise ValueError("Nested subject IDs must be unique")
    all_ids = set(subject_ids)
    outer_folds = results.get("outer_folds")
    if not isinstance(outer_folds, list) or not outer_folds:
        raise ValueError("Nested results require outer-fold records")

    protocol = results.get("protocol", {})
    for name in ("training_seed", "split_seed"):
        if isinstance(protocol.get(name), bool) or not isinstance(protocol.get(name), int):
            raise ValueError(f"Nested protocol requires an integer {name}")
    constants = {
        "inner_strategy": "shuffled_balanced_kfold",
        "selection_metric": "mean_raw_subject_spectral_correlation",
        "subject_weighting": "equal_subject_weight; pooled subject scores across inner folds",
        "tie_rule": "first candidate in declared order",
    }
    if any(protocol.get(key) != value for key, value in constants.items()):
        raise ValueError("Nested selection rules do not match the supported protocol")
    expected_outer = make_outer_splits(
        subject_ids, strategy=protocol.get("outer_strategy"),
        n_splits=protocol.get("outer_folds"), seed=protocol["split_seed"],
    )
    if protocol.get("outer_membership") != expected_outer or len(outer_folds) != len(expected_outer):
        raise ValueError("Outer memberships do not match the declared strategy and seed")
    candidates = results.get("candidates", [])
    candidate_ids = [candidate["candidate_id"] for candidate in candidates]
    if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Nested candidates must have unique IDs")
    candidates_by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
    execution_order = protocol.get("candidate_execution_order", [])
    if len(execution_order) != len(candidate_ids) or set(execution_order) != set(candidate_ids):
        raise ValueError("Candidate execution order must cover declared candidates once")

    outer_seen = set()
    prediction_seen = []
    seen_fold_numbers = set()
    for outer in outer_folds:
        fold_number = outer.get("outer_fold")
        if isinstance(fold_number, bool) or not isinstance(fold_number, int) or fold_number < 1:
            raise ValueError("Outer fold numbers must be positive integers")
        if fold_number in seen_fold_numbers:
            raise ValueError("Outer fold numbers must be unique")
        seen_fold_numbers.add(fold_number)
        train_ids = outer.get("training_subject_ids", [])
        test_ids = outer.get("test_subject_ids", [])
        if (not train_ids or not test_ids or len(set(train_ids)) != len(train_ids)
                or len(set(test_ids)) != len(test_ids)):
            raise ValueError("Outer split IDs must be nonempty and unique")
        if set(train_ids) & set(test_ids) or set(train_ids) | set(test_ids) != all_ids:
            raise ValueError("Outer training/test IDs must be disjoint and cover the cohort")
        if outer_seen.intersection(test_ids):
            raise ValueError("Outer test subjects must occur in exactly one fold")
        outer_seen.update(test_ids)

        inner_splits = outer.get("inner_splits", [])
        expected_seed = inner_split_seed(protocol["split_seed"], fold_number)
        expected_inner = make_inner_splits(
            train_ids, n_splits=protocol.get("inner_folds"), seed=expected_seed,
        )
        if outer.get("inner_split_seed") != expected_seed or inner_splits != expected_inner:
            raise ValueError("Inner splits do not match the declared count, memberships, and seed")
        candidate_scores = outer.get("candidate_scores", {})
        if set(candidate_scores) != set(candidate_ids):
            raise ValueError("Each outer fold must record scores for every declared candidate")
        for candidate_id in candidate_ids:
            rows = candidate_scores[candidate_id]
            row_ids = [row["subject_id"] for row in rows]
            if (len(row_ids) != len(set(row_ids)) or set(row_ids) != set(train_ids)
                    or any(not math.isfinite(float(row["r"])) or not -1 <= float(row["r"]) <= 1
                           for row in rows)):
                raise ValueError("Candidate inner scores must cover outer training subjects once")
        if set(outer.get("candidate_mean_raw_r", {})) != set(candidate_ids):
            raise ValueError("Nested result must save one mean inner score per candidate")
        means = {}
        for candidate_id in candidate_ids:
            scores = {row["subject_id"]: float(row["r"]) for row in candidate_scores[candidate_id]}
            means[candidate_id] = math.fsum(scores[value] for value in train_ids) / len(train_ids)
            if not math.isclose(means[candidate_id], float(outer["candidate_mean_raw_r"][candidate_id]),
                                abs_tol=1e-15, rel_tol=1e-15):
                raise ValueError("Saved candidate mean does not match its per-subject inner scores")
        expected_selected = candidate_ids[0]
        for candidate_id in candidate_ids[1:]:
            if means[candidate_id] > means[expected_selected]:
                expected_selected = candidate_id
        if outer.get("selected_candidate_id") not in candidate_ids:
            raise ValueError("Selected candidate must be in the declared candidate list")
        if outer["selected_candidate_id"] != expected_selected:
            raise ValueError("Selected candidate does not follow the declared metric and tie rule")
        checkpoint_path = Path(outer.get("checkpoint_path", ""))
        prediction_path = Path(outer.get("prediction_path", ""))
        if (not checkpoint_path.parts or not prediction_path.parts
                or checkpoint_path.is_absolute() or prediction_path.is_absolute()
                or ".." in checkpoint_path.parts or ".." in prediction_path.parts):
            raise ValueError("Nested artifact paths must be relative and remain inside the run folder")
        refit = outer.get("outer_refit", {})
        selected = candidates_by_id[outer["selected_candidate_id"]]
        expected_training = {**selected["training_config"], "seed": protocol["training_seed"]}
        if (refit.get("model_config") != selected["model_config"]
                or refit.get("training_config") != expected_training
                or refit.get("trained_epochs") != expected_training["epochs"]):
            raise ValueError("Outer-refit settings differ from the selected candidate or training seed")
        history = refit.get("training_history", [])
        trained_epochs = refit.get("trained_epochs")
        if (isinstance(trained_epochs, bool) or not isinstance(trained_epochs, int)
                or trained_epochs < 1 or len(history) != trained_epochs
                or [entry.get("epoch") for entry in history] != list(range(1, trained_epochs + 1))
                or any(not math.isfinite(float(entry["train_loss_before_step"])) for entry in history)):
            raise ValueError("Outer-refit history must contain one finite loss per fixed epoch")
        prediction_rows = outer.get("outer_subject_records", [])
        prediction_ids = [row["subject_id"] for row in prediction_rows]
        if len(prediction_ids) != len(set(prediction_ids)) or set(prediction_ids) != set(test_ids):
            raise ValueError("Outer subject records must cover each test subject exactly once")
        for row in prediction_rows:
            values = (float(row["analytical_r"]), float(row["learned_r"]),
                      float(row["raw_r_difference"]))
            if (any(not math.isfinite(value) for value in values)
                    or not -1 <= values[0] <= 1 or not -1 <= values[1] <= 1
                    or not math.isclose(values[2], values[1] - values[0], abs_tol=1e-15, rel_tol=1e-15)
                    or row.get("outer_fold") != fold_number
                    or row.get("selected_candidate_id") != outer["selected_candidate_id"]
                    or row.get("prediction_path") != prediction_path.as_posix()):
                raise ValueError("Outer subject score or artifact reference is inconsistent")
        prediction_seen.extend(prediction_ids)

    if outer_seen != all_ids or len(prediction_seen) != len(set(prediction_seen)):
        raise ValueError("Outer evaluation must produce exactly one prediction per subject")
    memberships = results.get("protocol", {}).get("outer_membership", [])
    if len(memberships) != len(outer_folds):
        raise ValueError("Protocol must save every realized outer membership")
    for membership, outer in zip(memberships, outer_folds):
        if (membership.get("outer_fold") != outer["outer_fold"]
                or membership.get("training_subject_ids") != outer["training_subject_ids"]
                or membership.get("test_subject_ids") != outer["test_subject_ids"]):
            raise ValueError("Realized outer membership differs from its fold record")
    rows = [row for outer in outer_folds for row in outer["outer_subject_records"]]
    validate_outer_summary(results.get("outer_summary"), summarize_outer_scores(rows, candidate_ids))
    return results


def summarize_outer_scores(rows, candidate_ids):
    """Calculate equally weighted outer metrics from subject records."""
    if not rows:
        raise ValueError("Outer summary requires subject records")
    return {
        "n_subject_predictions": len(rows),
        "mean_analytical_r": math.fsum(row["analytical_r"] for row in rows) / len(rows),
        "mean_selected_mlp_r": math.fsum(row["learned_r"] for row in rows) / len(rows),
        "mean_raw_r_difference": math.fsum(row["raw_r_difference"] for row in rows) / len(rows),
        "selected_candidate_counts": {
            candidate_id: sum(row["selected_candidate_id"] == candidate_id for row in rows)
            for candidate_id in candidate_ids
        },
    }


def validate_outer_summary(saved, expected):
    """Reject aggregate values that contradict validated subject records."""
    if not isinstance(saved, dict) or set(saved) != set(expected):
        raise ValueError("Outer summary must contain all calculated metrics")
    for key, value in expected.items():
        if isinstance(value, float):
            matches = math.isclose(float(saved[key]), value, abs_tol=1e-12, rel_tol=1e-12)
        else:
            matches = saved[key] == value
        if not matches:
            raise ValueError(f"Outer summary differs from subject records: {key}")


def _matching_statistics(saved, expected):
    """Compare saved tests while allowing numerical-library roundoff."""
    if isinstance(expected, dict):
        return (isinstance(saved, dict) and set(saved) == set(expected)
                and all(_matching_statistics(saved[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return (isinstance(saved, list) and len(saved) == len(expected)
                and all(_matching_statistics(left, right) for left, right in zip(saved, expected)))
    if isinstance(expected, float):
        return (isinstance(saved, (int, float)) and not isinstance(saved, bool)
                and math.isclose(saved, expected, abs_tol=1e-12, rel_tol=1e-12))
    return type(saved) is type(expected) and saved == expected
