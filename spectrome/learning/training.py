"""Fit learned filters: one fit, and leave-one-subject-out over the cohort."""

from pathlib import Path

import torch

from spectrome.filters import build_filters, normalize_config

from .data import prepare_subject
from .records import RUN_FORMAT, fitted_state, save_torch, weights_record
from .spectra import (
    LOSS_PREPROCESSING, SCORING_ID, batch_correlations, dense_filters, evaluate_filter, stack_subjects,
)


def train_filter(training_subjects, omega, model_config, training_config, *, label="fit"):
    """Fit one ``FilterSet`` and return it plus the pre-update loss history.

    ``training_subjects`` must already contain only the subjects used for the
    fit. This function does not make splits, inspect held-out subjects, choose
    settings, write files, or create plots.
    """
    epochs = training_config["epochs"]
    # Reset the seed immediately before every new model, so neither the splits
    # nor the order of fits can change an initialization.
    torch.manual_seed(training_config["seed"])
    model = build_filters(model_config, omega)
    optimizer = torch.optim.Adam(model.parameters(), lr=training_config["learning_rate"])
    batch = stack_subjects(training_subjects)
    print(f"Starting {label}", flush=True)
    history = []
    for epoch in range(1, epochs + 1):
        # Call the filters once per epoch and score all training subjects together.
        optimizer.zero_grad()
        loss = 1 - batch_correlations(batch, **model(omega, batch["parameters"])).mean()

        # Differentiate the mean subject loss and update only the filter weights.
        loss.backward()
        if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise ValueError(f"Epoch {epoch}: nonfinite gradient")
        optimizer.step()

        # Record the loss measured before this epoch's update.
        history.append({"epoch": epoch, "train_loss_before_step": loss.item()})
        if epoch in (1, epochs) or epoch % 100 == 0:
            print(f"{label} epoch={epoch}/{epochs} train_loss={loss.item():.6f}", flush=True)
    model.eval()
    return model, history


def run_loocv(cache, output_dir, model_config, training_config):
    """Train on all subjects but one, predict that one, and repeat for every subject.

    Every fold uses the same settings and the final epoch. No held-out score
    chooses anything. Save ``weights.pt`` after each fold and ``results.pt``
    once all folds are done.
    """
    subjects = [prepare_subject(subject) for subject in cache["subjects"]]
    if len(subjects) < 2:
        raise ValueError("LOOCV requires at least two subjects")
    omega = cache["omega"]
    output_dir = Path(output_dir)
    model_config = {"filters": normalize_config(model_config)}
    weights = weights_record("leave_one_subject_out", cache["sha256"])
    folds = []
    for number, held_out in enumerate(subjects, start=1):
        # 1. Fit fresh filters without the held-out subject.
        training_subjects = [subject for subject in subjects if subject is not held_out]
        label = f"fold={number}/{len(subjects)} subject={held_out['subject_id']}"
        model, history = train_filter(training_subjects, omega, model_config, training_config, label=label)

        # 2. Predict the held-out subject once, and score the training subjects for reference.
        evaluation = evaluate_filter(model, [held_out], omega)[0]
        training_scores = evaluate_filter(model, training_subjects, omega)
        training_ids = [subject["subject_id"] for subject in training_subjects]
        fold = {
            "fold": number,
            "held_out_subject_id": evaluation.pop("subject_id"),
            "training_subject_ids": training_ids,
            "history": history,
            "trained_epochs": training_config["epochs"],
            "analytical_training_correlation": _mean(training_scores, "analytical_correlation"),
            "learned_training_correlation": torch.tensor(
                [row["learned_correlation"] for row in training_scores], dtype=torch.float64).mean().item(),
            **evaluation,
        }
        dense = dense_filters(model, model_config, [held_out])
        if dense is not None:
            fold["dense_filter"] = dense
        folds.append(fold)

        # 3. Save the fitted weights as folds complete.
        weights["folds"][number] = {
            "held_out_subject_id": held_out["subject_id"],
            "training_subject_ids": training_ids,
            "model_config": model_config, "state_dict": fitted_state(model),
        }
        save_torch(output_dir / "weights.pt", weights)
        print(f"Finished {label}", flush=True)

    results = {
        "format_version": RUN_FORMAT,
        "evaluation": "leave_one_subject_out",
        "model_config": model_config,
        "cache_sha256": cache["sha256"],
        "training_config": {**training_config, "optimizer": "Adam"},
        "selection_rule": "final epoch of fixed budget; no held-out selection",
        "frequencies_hz": cache["frequencies_hz"],
        "preprocessing_id": cache["preprocessing_id"],
        "loss_preprocessing": LOSS_PREPROCESSING,
        "scoring_id": SCORING_ID,
        "forward_sha256": cache["forward_sha256"],
        "subjects": [{key: subject[key] for key in (
            "subject_id", "provenance", "observed_regions", "parameters")} for subject in subjects],
        "torch_version": str(torch.__version__),
        "folds": folds,
        **{f"mean_{key}": _mean(folds, key) for key in (
            "analytical_correlation", "learned_correlation", "correlation_difference")},
    }
    save_torch(output_dir / "results.pt", results)
    return results


def _mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)
