"""Train a fixed configuration with leave-one-subject-out folds."""

import json
from pathlib import Path

import torch

from ..data.data import prepare_spectral_subject
from ..data.helpers import validate_training_cache
from ..spectra import SCORING_ID, dense_mlp_filters, evaluate_filter, subject_correlation
from .nested_cv import report_epoch_progress
from .records import RUN_FORMAT, fitted_state, save_torch_atomic, weights_record
from .settings import validate_fit_settings
from .training import train_filter


def run_loocv(cache, output_dir, *, model_config, training_config, cache_sha256):
    """Fit the declared settings and save one results and one weights artifact."""
    model_config = json.loads(json.dumps(model_config))
    validate_fit_settings(model_config, training_config)
    epochs = training_config["epochs"]
    forward_hash = validate_training_cache(cache)
    subjects = cache["subjects"]
    subject_ids = [subject["subject_id"] for subject in subjects]
    if len(subjects) < 2 or len(set(subject_ids)) != len(subject_ids):
        raise ValueError("LOOCV requires at least two subjects with unique IDs")
    subjects = [prepare_spectral_subject(subject) for subject in subjects]
    with torch.no_grad():
        analytical_scores = [subject_correlation(subject).item() for subject in subjects]
    omega = cache["omega"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = weights_record("leave_one_subject_out", cache_sha256)
    metadata = {
        "format_version": RUN_FORMAT,
        "evaluation": "leave_one_subject_out",
        "model_config": model_config,
        "cache_sha256": cache_sha256,
        "training_config": {**training_config, "optimizer": "Adam"},
        "selection_rule": "final epoch of fixed budget; no held-out selection",
        "frequencies_hz": cache["frequencies_hz"],
        "preprocessing_id": cache["preprocessing_id"],
        "loss_preprocessing": "magnitude_conv5_sqrt_floor1e-12_demean",
        "scoring_id": SCORING_ID,
        "forward_sha256": forward_hash,
        "subjects": [{key: subject[key] for key in (
            "subject_id", "provenance", "observed_regions", "parameters"
        )} for subject in subjects],
        "torch_version": str(torch.__version__),
    }
    folds = []
    for held_out_index, held_out in enumerate(subjects):
        training_subjects = [subject for index, subject in enumerate(subjects)
                             if index != held_out_index]

        label = f"fold={held_out_index + 1}/{len(subjects)} subject={held_out['subject_id']}"
        print(f"Starting {label}", flush=True)
        model, history = train_filter(
            training_subjects, omega, model_config, training_config,
            on_epoch=report_epoch_progress(label, epochs),
        )
        evaluation = evaluate_filter(model, [held_out], omega)[0]
        with torch.no_grad():
            analytical_training_score = sum(
                score for index, score in enumerate(analytical_scores)
                if index != held_out_index
            ) / len(training_subjects)
            if model.needs_context:
                train_filter_scores = [
                    subject_correlation(subject, model(omega, subject["parameters"]))
                    for subject in training_subjects
                ]
            else:
                filters = model(omega)
                train_filter_scores = [subject_correlation(subject, filters)
                                       for subject in training_subjects]
            learned_training_score = torch.stack(train_filter_scores).mean().item()

        fold = {
            "fold": held_out_index + 1,
            "held_out_subject_id": held_out["subject_id"],
            "training_subject_ids": [subject["subject_id"] for subject in training_subjects],
            "history": history,
            "trained_epochs": epochs,
            "analytical_training_correlation": analytical_training_score,
            "learned_training_correlation": learned_training_score,
            "analytical_correlation": analytical_scores[held_out_index],
            "learned_correlation": evaluation["learned_correlation"],
            "correlation_difference": (evaluation["learned_correlation"]
                                       - analytical_scores[held_out_index]),
            "analytical_prediction": evaluation["analytical_prediction"],
            "learned_prediction": evaluation["learned_prediction"],
            "Fe_graph": evaluation["Fe_graph"],
            "Fe_local": evaluation["Fe_local"],
        }
        dense = dense_mlp_filters(model, model_config, [held_out])
        if dense is not None:
            fold["dense_filter"] = dense
        weights["folds"][fold["fold"]] = {
            "held_out_subject_id": fold["held_out_subject_id"],
            "training_subject_ids": fold["training_subject_ids"],
            "model_config": model_config, "state_dict": fitted_state(model),
        }
        save_torch_atomic(output_dir / "weights.pt", weights)
        print(f"Finished {label}", flush=True)
        folds.append(fold)

    results = {
        **metadata,
        "folds": folds,
        "mean_analytical_correlation": sum(f["analytical_correlation"] for f in folds) / len(folds),
        "mean_learned_correlation": sum(f["learned_correlation"] for f in folds) / len(folds),
        "mean_correlation_difference": sum(f["correlation_difference"] for f in folds) / len(folds),
    }
    save_torch_atomic(output_dir / "results.pt", results)
    return results
