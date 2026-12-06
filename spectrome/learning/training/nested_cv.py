"""Select settings inside each outer training set, then refit and evaluate."""

from datetime import datetime, timezone
import math
from pathlib import Path

from ..data.data import prepare_spectral_subject
from ..spectra import SCORING_ID, evaluate_filter
from .records import save_checkpoint, save_json_atomic
from .settings import validate_candidate_scores
from .splits import inner_split_seed, prepare_nested_evaluation
from .training import train_filter


def select_candidate(candidates, candidate_scores, subject_ids):
    """Select by pooled raw subject r, with declared candidate order as tie rule."""
    validate_candidate_scores(candidates, candidate_scores, subject_ids)
    ids = list(subject_ids)
    declared_ids = [candidate["candidate_id"] for candidate in candidates]
    # Pool subject scores so every subject has equal weight.
    means = {}
    for candidate_id in declared_ids:
        scores = candidate_scores[candidate_id]
        values = [float(scores[subject_id]) for subject_id in ids]
        means[candidate_id] = math.fsum(values) / len(values)
    # Keep the first declared candidate when mean scores tie.
    selected = declared_ids[0]
    for candidate_id in declared_ids[1:]:
        if means[candidate_id] > means[selected]:
            selected = candidate_id
    return selected, means


def nested_cross_validate(cache, output_dir, protocol, *, source_sha256,
                          cache_sha256, candidate_execution_order=None):
    """Run nested subject-level selection and save auditable fold records.

    ``output_dir`` must already exist and belong to a fresh run. The caller
    owns cache acquisition and run-status metadata.
    """
    # 1. Validate inputs and prepare all subject splits before fitting.
    candidates, execution_order, outer_splits, inner_splits_by_outer = prepare_nested_evaluation(
        cache, protocol, candidate_execution_order,
    )
    output_dir = Path(output_dir)
    training_seed = protocol["training_seed"]
    prepared_subjects = [prepare_spectral_subject(subject) for subject in cache["subjects"]]
    subjects_by_id = {subject["subject_id"]: subject for subject in prepared_subjects}
    result = create_nested_result(
        cache, protocol, outer_splits, candidates, execution_order,
        source_sha256=source_sha256, cache_sha256=cache_sha256,
    )
    result_path = output_dir / "nested_results.json"
    save_json_atomic(result_path, result)
    candidates_by_id = {candidate["candidate_id"]: candidate for candidate in candidates}

    try:
        for outer_split in outer_splits:
            outer_fold = outer_split["outer_fold"]
            train_ids = outer_split["training_subject_ids"]
            test_ids = outer_split["test_subject_ids"]
            inner_splits = inner_splits_by_outer[outer_fold]
            # 2. Compare configurations using only inner training/validation subjects.
            scores_by_candidate = {candidate_id: {} for candidate_id in candidates_by_id}
            for candidate_id in execution_order:
                candidate = candidates_by_id[candidate_id]
                model_config = candidate["model_config"]
                train_config = {
                    **candidate["training_config"],
                    "seed": training_seed,
                }
                for inner_split in inner_splits:
                    progress = nested_fit_progress(
                        outer_fold, len(outer_splits), candidate, inner_split, len(inner_splits),
                    )
                    model, _history = train_filter(
                        [subjects_by_id[value] for value in inner_split["training_subject_ids"]],
                        cache["omega"], model_config, train_config,
                        on_epoch=progress,
                    )
                    validation_results = evaluate_filter(
                        model,
                        [subjects_by_id[value] for value in inner_split["validation_subject_ids"]],
                        cache["omega"],
                    )
                    for row in validation_results:
                        scores_by_candidate[candidate_id][row["subject_id"]] = row["learned_correlation"]
            # 3. Select settings from the inner validation scores.
            selected_id, candidate_means = select_candidate(
                candidates, scores_by_candidate, train_ids
            )
            selected_candidate = candidates_by_id[selected_id]
            selected_train_config = {
                **selected_candidate["training_config"],
                "seed": training_seed,
            }
            # 4. Start fresh and fit the selected settings on all outer-training subjects.
            progress = nested_fit_progress(outer_fold, len(outer_splits), selected_candidate)
            outer_model, outer_history = train_filter(
                [subjects_by_id[value] for value in train_ids], cache["omega"],
                selected_candidate["model_config"], selected_train_config,
                on_epoch=progress,
            )
            # 5. Evaluate the reserved outer-test subjects once after selection and refitting.
            outer_evaluation = evaluate_filter(
                outer_model, [subjects_by_id[value] for value in test_ids], cache["omega"]
            )

            # 6. Save the fitted weights, predictions, and selection evidence.
            outer_record = save_nested_fold(
                output_dir, result, outer_split, inner_splits, selected_candidate,
                scores_by_candidate, candidate_means, outer_model,
                outer_history, outer_evaluation,
            )
            result["outer_folds"].append(outer_record)
            save_json_atomic(result_path, result)

        # Summarize only the outer held-out predictions for final reporting.
        complete_nested_result(result, result_path)
        return result
    except Exception as error:
        result["status"] = "failed"
        result["failure"] = f"{type(error).__name__}: {error}"
        save_json_atomic(result_path, result)
        raise


# Progress and nested result records


def nested_fit_progress(outer_fold, outer_count, candidate, inner_split=None, inner_count=None):
    """Label one fit and return its bounded epoch reporter."""
    candidate_id = candidate["candidate_id"]
    if inner_split is None:
        label = f"outer={outer_fold}/{outer_count} refit={candidate_id}"
    else:
        label = (f"outer={outer_fold}/{outer_count} candidate={candidate_id} "
                 f"inner={inner_split['inner_fold']}/{inner_count}")
    print(f"Starting {label}", flush=True)
    return report_nested_epoch(label, candidate["training_config"]["epochs"])


def report_nested_epoch(label, epochs):
    """Return a bounded progress callback for one nested fit."""
    def report(entry):
        epoch = entry["epoch"]
        if epoch in (1, epochs) or epoch % 100 == 0:
            print(f"{label} epoch={epoch}/{epochs} "
                  f"train_loss={entry['train_loss_before_step']:.6f}", flush=True)
    return report


def create_nested_result(cache, protocol, splits, candidates, execution_order, *,
                         source_sha256, cache_sha256):
    """Build the run record without fitting or writing files."""
    subject_ids = [subject["subject_id"] for subject in cache["subjects"]]
    outer_strategy = protocol["outer_strategy"]
    inner_folds = protocol["inner_folds"]
    split_seed = protocol["split_seed"]
    training_seed = protocol["training_seed"]
    declared_comparisons = protocol.get("declared_comparisons", [])
    protocol_record = {
        "outer_strategy": "leave_one_subject_out" if outer_strategy in {
            "leave_one_out", "leave_one_subject_out"
        } else "grouped_kfold",
        "outer_folds": len(splits),
        "outer_membership": splits,
        "inner_strategy": "shuffled_balanced_kfold",
        "inner_folds": inner_folds,
        "split_seed": split_seed,
        "training_seed": training_seed,
        "selection_metric": "mean_raw_subject_spectral_correlation",
        "subject_weighting": "equal_subject_weight; pooled subject scores across inner folds",
        "tie_rule": "first candidate in declared order",
        "candidate_execution_order": list(execution_order),
        "declared_comparisons": list(declared_comparisons),
    }
    return {
        "format_version": 1,
        "evaluation": "nested_cross_validation",
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scoring_id": SCORING_ID,
        "loss_preprocessing": "magnitude_conv5_sqrt_floor1e-12_demean",
        "subject_ids": subject_ids,
        "subject_metadata": [{
            "subject_id": subject["subject_id"],
            "provenance": subject["provenance"],
            "observed_regions": subject["observed_regions"].tolist(),
            "parameters": {name: value.item() for name, value in subject["parameters"].items()},
        } for subject in cache["subjects"]],
        "preprocessing_id": cache["preprocessing_id"],
        "frequencies_hz": cache["frequencies_hz"].tolist(),
        "forward_sha256": cache["forward_sha256"],
        "cache_sha256": cache_sha256,
        "source_sha256": source_sha256,
        "protocol": protocol_record,
        "candidates": candidates,
        "outer_folds": [],
    }


def save_nested_fold(output_dir, result, outer, inner_splits, selected,
                     candidate_scores, candidate_means, model, history, evaluation):
    """Save weights and predictions, then return one outer-fold record."""
    outer_fold = outer["outer_fold"]
    train_ids = outer["training_subject_ids"]
    test_ids = outer["test_subject_ids"]
    selected_id = selected["candidate_id"]
    selected_train_config = {**selected["training_config"], "seed": result["protocol"]["training_seed"]}
    checkpoint_path = Path("checkpoints") / f"outer-fold-{outer_fold:03d}.pt"
    checkpoint = {
        "format_version": 1,
        "evaluation": "nested_cross_validation",
        "outer_fold": outer_fold,
        "model_config": selected["model_config"],
        "training_config": selected_train_config,
        "selected_candidate_id": selected_id,
        "training_subject_ids": train_ids,
        "test_subject_ids": test_ids,
        "inner_splits": inner_splits,
        "cache_sha256": result["cache_sha256"],
        "forward_sha256": result["forward_sha256"],
        "source_sha256": result["source_sha256"],
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.checkpoint_state_dict().items()
        },
    }
    save_checkpoint(output_dir / checkpoint_path, checkpoint)
    prediction_path = Path("predictions") / f"outer-fold-{outer_fold:03d}.pt"
    save_checkpoint(output_dir / prediction_path, {
        "outer_fold": outer_fold,
        "selected_candidate_id": selected_id,
        "subject_predictions": {
            row["subject_id"]: {
                key: row[key] for key in (
                    "analytical_prediction", "learned_prediction", "Fe_graph"
                )
            }
            for row in evaluation
        },
    })
    outer_records = [{
        "outer_fold": outer_fold,
        "subject_id": row["subject_id"],
        "selected_candidate_id": selected_id,
        "analytical_r": row["analytical_correlation"],
        "learned_r": row["learned_correlation"],
        "raw_r_difference": row["correlation_difference"],
        "prediction_path": prediction_path.as_posix(),
    } for row in evaluation]
    candidate_records = {}
    for candidate in result["candidates"]:
        candidate_id = candidate["candidate_id"]
        candidate_records[candidate_id] = [{
            "subject_id": subject_id,
            "r": float(candidate_scores[candidate_id][subject_id]),
        } for subject_id in train_ids]
    outer_record = {
        "outer_fold": outer_fold,
        "training_subject_ids": train_ids,
        "test_subject_ids": test_ids,
        "inner_split_seed": inner_split_seed(result["protocol"]["split_seed"], outer_fold),
        "inner_splits": inner_splits,
        "candidate_scores": candidate_records,
        "candidate_mean_raw_r": candidate_means,
        "selected_candidate_id": selected_id,
        "outer_refit": {
            "model_config": selected["model_config"],
            "training_config": selected_train_config,
            "trained_epochs": selected_train_config["epochs"],
            "training_history": history,
        },
        "checkpoint_path": checkpoint_path.as_posix(),
        "prediction_path": prediction_path.as_posix(),
        "outer_subject_records": outer_records,
    }
    return outer_record


def complete_nested_result(result, result_path):
    """Calculate final summaries, validate the records, and save completion."""
    from ..analysis.nested import summarize_outer_scores, validate_nested_results

    subject_records = [
        row for outer in result["outer_folds"]
        for row in outer["outer_subject_records"]
    ]
    candidate_ids = [candidate["candidate_id"] for candidate in result["candidates"]]
    result["outer_summary"] = summarize_outer_scores(subject_records, candidate_ids)
    result["statistics"] = []
    if "selected_mlp_vs_analytical" in result["protocol"]["declared_comparisons"]:
        from ..analysis.statistics import paired_fisher_z_test
        result["statistics"].append(paired_fisher_z_test(
            {row["subject_id"]: row["learned_r"] for row in subject_records},
            {row["subject_id"]: row["analytical_r"] for row in subject_records},
            left_label="nested_selected_mlp",
            right_label="analytical",
            contrast="selected_mlp_vs_analytical",
            expected_subject_ids=result["subject_ids"],
            provenance={
                "cache_sha256": result["cache_sha256"],
                "preprocessing_id": result["preprocessing_id"],
                "forward_sha256": result["forward_sha256"],
                "scoring_id": SCORING_ID,
            },
        ))
    result["status"] = "complete"
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    validate_nested_results(result)
    save_json_atomic(result_path, result)
