"""Nested cross-validation: choose settings inside each outer training set.

The outer folds hold subjects out for the final score. Inside each outer
training set, inner folds score every candidate configuration. The best
candidate is refitted on the whole outer training set and predicts the
held-out subjects once, so no held-out score influences a choice.
"""

from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np

from .analysis.metrics import paired_fisher_z
from .data import prepare_subject
from .records import RUN_FORMAT, fitted_state, load_run, save_torch, weights_record
from .spectra import LOSS_PREPROCESSING, SCORING_ID, dense_filters, evaluate_filter
from .training import train_filter

COMPARISON = "selected_mlp_vs_analytical"


def nested_cross_validate(cache, output_dir, protocol, source_sha256):
    """Run nested selection over subjects and save ``results.pt`` and ``weights.pt``.

    ``protocol`` is a checked entry of the experiment config. This function
    does not choose the candidates or the numbers of folds.
    """
    # 1. Prepare the subjects and all outer splits before fitting anything.
    started = datetime.now(timezone.utc).isoformat()
    subjects = {subject["subject_id"]: prepare_subject(subject) for subject in cache["subjects"]}
    omega = cache["omega"]
    candidates = {candidate["candidate_id"]: candidate for candidate in protocol["candidates"]}
    outer_splits = make_outer_splits(list(subjects), protocol)
    output_dir = Path(output_dir)
    weights = weights_record("nested_cross_validation", cache["sha256"])
    outer_folds = []

    def fit(candidate, subject_ids, label):
        training_config = {**candidate["training_config"], "seed": protocol["training_seed"]}
        return train_filter([subjects[subject_id] for subject_id in subject_ids], omega,
                            candidate["model_config"], training_config, label=label)

    for outer in outer_splits:
        number, train_ids, test_ids = (outer["outer_fold"], outer["training_subject_ids"],
                                       outer["test_subject_ids"])
        label = f"outer={number}/{len(outer_splits)}"
        inner_seed = inner_split_seed(protocol["split_seed"], number)
        inner_splits = make_inner_splits(train_ids, protocol["inner_folds"], inner_seed)

        # 2. Score every candidate on the inner validation subjects.
        inner_scores = {candidate_id: {} for candidate_id in candidates}
        inner_history = []
        for candidate_id, candidate in candidates.items():
            for inner in inner_splits:
                model, history = fit(
                    candidate, inner["training_subject_ids"],
                    f"{label} candidate={candidate_id} inner={inner['inner_fold']}/{len(inner_splits)}")
                validation = evaluate_filter(
                    model, [subjects[subject_id] for subject_id in inner["validation_subject_ids"]], omega)
                inner_scores[candidate_id].update(
                    {row["subject_id"]: row["learned_correlation"] for row in validation})
                inner_history.append({"candidate_id": candidate_id, "inner_fold": inner["inner_fold"],
                                      "history": history})

        # 3. Select the candidate with the best mean validation score.
        selected_id, mean_scores = select_candidate(inner_scores, train_ids)
        selected = candidates[selected_id]

        # 4. Fit the selected settings again, from the start, on all outer-training subjects.
        model, history = fit(selected, train_ids, f"{label} refit={selected_id}")

        # 5. Predict the held-out subjects once.
        test_subjects = [subjects[subject_id] for subject_id in test_ids]
        evaluation = evaluate_filter(model, test_subjects, omega)

        # 6. Keep the predictions, the weights and the evidence for the selection.
        outer_folds.append({
            "outer_fold": number,
            "training_subject_ids": train_ids,
            "test_subject_ids": test_ids,
            "inner_split_seed": inner_seed,
            "inner_splits": inner_splits,
            "candidate_scores": {
                candidate_id: [{"subject_id": subject_id, "r": scores[subject_id]} for subject_id in train_ids]
                for candidate_id, scores in inner_scores.items()},
            "candidate_mean_raw_r": mean_scores,
            "selected_candidate_id": selected_id,
            "outer_refit": {
                "model_config": selected["model_config"],
                "training_config": {**selected["training_config"], "seed": protocol["training_seed"]},
                "trained_epochs": selected["training_config"]["epochs"],
                "training_history": history,
            },
            "outer_subject_records": [{
                "outer_fold": number, "subject_id": row["subject_id"],
                "selected_candidate_id": selected_id,
                "analytical_r": row["analytical_correlation"],
                "learned_r": row["learned_correlation"],
                "raw_r_difference": row["correlation_difference"],
            } for row in evaluation],
            "subject_predictions": {row["subject_id"]: {key: row[key] for key in (
                "analytical_prediction", "learned_prediction", "Fe_graph", "Fe_local")} for row in evaluation},
            "inner_training_history": inner_history,
            "dense_filter": dense_filters(model, selected["model_config"], test_subjects),
        })
        weights["folds"][number] = {
            "model_config": selected["model_config"], "training_subject_ids": train_ids,
            "test_subject_ids": test_ids, "state_dict": fitted_state(model),
        }
        save_torch(output_dir / "weights.pt", weights)
        print(f"Finished {label}", flush=True)

    results = nested_record(cache, protocol, outer_splits, outer_folds, source_sha256, started)
    save_torch(output_dir / "results.pt", results)
    return results


def make_outer_splits(subject_ids, protocol):
    """Hold out each subject once, alone or in shuffled groups of near-equal size."""
    if protocol["outer_strategy"] == "leave_one_subject_out":
        groups = [[subject_id] for subject_id in subject_ids]
    else:
        groups = shuffled_groups(subject_ids, protocol["outer_folds"], protocol["split_seed"])
    return [{
        "outer_fold": number,
        "strategy": protocol["outer_strategy"],
        "training_subject_ids": [subject_id for subject_id in subject_ids if subject_id not in group],
        "test_subject_ids": group,
    } for number, group in enumerate(groups, start=1)]


def make_inner_splits(subject_ids, n_folds, seed):
    """Split one outer training set so that each subject validates exactly once."""
    return [{
        "inner_fold": number,
        "training_subject_ids": [subject_id for subject_id in subject_ids if subject_id not in group],
        "validation_subject_ids": group,
    } for number, group in enumerate(shuffled_groups(subject_ids, n_folds, seed), start=1)]


def shuffled_groups(subject_ids, n_groups, seed):
    """Partition subjects at random; each group keeps the cohort order."""
    if not 2 <= n_groups <= len(subject_ids):
        raise ValueError(f"Cannot split {len(subject_ids)} subjects into {n_groups} folds")
    permutation = np.random.default_rng(seed).permutation(len(subject_ids))
    return [[subject_ids[index] for index in sorted(group)]
            for group in np.array_split(permutation, n_groups)]


def inner_split_seed(split_seed, outer_fold):
    """Give each outer fold its own split seed, separate from the training seed."""
    return int(np.random.SeedSequence([split_seed, outer_fold]).generate_state(1)[0])


def select_candidate(scores, subject_ids):
    """Return the candidate with the highest mean r and every candidate's mean.

    ``scores`` maps each candidate to its validation r per subject. Subjects
    are pooled across inner folds, so each has equal weight. The first declared
    candidate wins a tie.
    """
    means = {candidate_id: math.fsum(values[subject_id] for subject_id in subject_ids) / len(subject_ids)
             for candidate_id, values in scores.items()}
    return max(means, key=means.get), means


def nested_record(cache, protocol, outer_splits, outer_folds, source_sha256, started):
    """Assemble ``results.pt``: provenance, realized protocol, folds and summary."""
    rows = [row for outer in outer_folds for row in outer["outer_subject_records"]]
    results = {
        "format_version": RUN_FORMAT,
        "evaluation": "nested_cross_validation",
        "status": "complete",
        "created_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scoring_id": SCORING_ID,
        "loss_preprocessing": LOSS_PREPROCESSING,
        "subject_ids": [subject["subject_id"] for subject in cache["subjects"]],
        "subject_metadata": [{
            "subject_id": subject["subject_id"],
            "provenance": subject["provenance"],
            "observed_regions": subject["observed_regions"].tolist(),
            "parameters": {name: value.item() for name, value in subject["parameters"].items()},
        } for subject in cache["subjects"]],
        "preprocessing_id": cache["preprocessing_id"],
        "frequencies_hz": cache["frequencies_hz"].tolist(),
        "forward_sha256": cache["forward_sha256"],
        "cache_sha256": cache["sha256"],
        "source_sha256": source_sha256,
        "protocol": realized_protocol(protocol, outer_splits),
        "candidates": protocol["candidates"],
        "outer_folds": outer_folds,
        "outer_summary": {
            "n_subject_predictions": len(rows),
            "mean_analytical_r": math.fsum(row["analytical_r"] for row in rows) / len(rows),
            "mean_selected_mlp_r": math.fsum(row["learned_r"] for row in rows) / len(rows),
            "mean_raw_r_difference": math.fsum(row["raw_r_difference"] for row in rows) / len(rows),
            "selected_candidate_counts": {
                candidate["candidate_id"]: sum(row["selected_candidate_id"] == candidate["candidate_id"]
                                               for row in rows)
                for candidate in protocol["candidates"]},
        },
        "statistics": [],
    }
    if COMPARISON in protocol["declared_comparisons"]:
        results["statistics"].append(selected_vs_analytical(rows, results))
    return results


def realized_protocol(protocol, outer_splits):
    """The declared protocol with its realized splits and fixed selection rules."""
    return {
        "outer_strategy": protocol["outer_strategy"],
        "outer_folds": len(outer_splits),
        "outer_membership": outer_splits,
        "inner_strategy": "shuffled_balanced_kfold",
        "inner_folds": protocol["inner_folds"],
        "split_seed": protocol["split_seed"],
        "training_seed": protocol["training_seed"],
        "selection_metric": "mean_raw_subject_spectral_correlation",
        "subject_weighting": "equal_subject_weight; pooled subject scores across inner folds",
        "tie_rule": "first candidate in declared order",
        "candidate_execution_order": [candidate["candidate_id"] for candidate in protocol["candidates"]],
        "declared_comparisons": list(protocol["declared_comparisons"]),
    }


def selected_vs_analytical(rows, results):
    """Describe the paired Fisher-z test of the selected MLPs against the analytical model."""
    by_subject = {row["subject_id"]: row for row in rows}
    rows = [by_subject[subject_id] for subject_id in results["subject_ids"]]
    learned = np.array([row["learned_r"] for row in rows])
    analytical = np.array([row["analytical_r"] for row in rows])
    test = paired_fisher_z(learned, analytical)
    return {
        "contrast": COMPARISON,
        "left_label": "nested_selected_mlp",
        "right_label": "analytical",
        "method": "two-sided paired t-test on per-subject Fisher z of mean regional r",
        "status": "ok",
        "diagnostic": None,
        "n_subject_pairs": test["n"],
        "degrees_of_freedom": test["df"],
        "t_statistic": test["t"],
        "p_value_unadjusted": test["p"],
        "adjustment": None,
        "raw_r_gain_mean": float((learned - analytical).mean()),
        "raw_r_gain_sd": float((learned - analytical).std(ddof=1)),
        "fisher_z_difference_mean": test["mean_z"],
        "fisher_z_difference_sd": test["sd_z"],
        "fisher_z_difference_standard_error": test["se_z"],
        "fisher_z_difference_95_percent_ci": {
            "scale": "Fisher z difference", "low": test["ci95_low_z"], "high": test["ci95_high_z"]},
        "provenance": {key: results[key] for key in (
            "cache_sha256", "preprocessing_id", "forward_sha256", "scoring_id")},
        "independence_note": (
            "Subjects are the paired sampling unit. Cross-validation training sets overlap; "
            "these p-values are exploratory and do not remove model-selection bias."),
        "subject_rows": [{
            "subject_id": row["subject_id"],
            "nested_selected_mlp_r": row["learned_r"],
            "analytical_r": row["analytical_r"],
            "nested_selected_mlp_fisher_z": float(np.arctanh(row["learned_r"])),
            "analytical_fisher_z": float(np.arctanh(row["analytical_r"])),
            "fisher_z_difference": float(np.arctanh(row["learned_r"]) - np.arctanh(row["analytical_r"])),
            "raw_r_difference": row["learned_r"] - row["analytical_r"],
        } for row in rows],
    }


def load_nested_run(run_dir, cache=None):
    """Load a nested run and check that every choice in it can be reproduced.

    ``load_run`` replays the weights and matches the held-out subjects. This
    adds the protocol, the seeded splits and the candidate selection.
    """
    run = load_run(run_dir, cache)
    results, protocol = run["results"], run["config"]["protocol"]
    candidates = {candidate["candidate_id"]: candidate for candidate in protocol["candidates"]}

    # The realized protocol, including every outer split, follows from the config.
    outer_splits = make_outer_splits(results["subject_ids"], protocol)
    if (results["candidates"] != protocol["candidates"]
            or results["protocol"] != realized_protocol(protocol, outer_splits)):
        raise ValueError("Nested results do not follow the configured protocol")

    for split, outer in zip(outer_splits, results["outer_folds"], strict=True):
        # The inner splits follow from their seeds.
        train_ids = split["training_subject_ids"]
        seed = inner_split_seed(protocol["split_seed"], split["outer_fold"])
        if (any(outer[key] != split[key] for key in ("outer_fold", "training_subject_ids", "test_subject_ids"))
                or outer["inner_split_seed"] != seed
                or outer["inner_splits"] != make_inner_splits(train_ids, protocol["inner_folds"], seed)):
            raise ValueError("Nested splits do not follow from their seeds")

        # The selected candidate follows from the inner scores, and the refit used its settings.
        scores = {candidate_id: {row["subject_id"]: row["r"] for row in outer["candidate_scores"][candidate_id]}
                  for candidate_id in candidates}
        selected_id, means = select_candidate(scores, train_ids)
        refit, selected = outer["outer_refit"], candidates[selected_id]
        if (outer["selected_candidate_id"] != selected_id or outer["candidate_mean_raw_r"] != means
                or refit["model_config"] != selected["model_config"]
                or refit["training_config"] != {**selected["training_config"], "seed": protocol["training_seed"]}):
            raise ValueError("The selected candidate does not follow from the inner scores")
    return run
