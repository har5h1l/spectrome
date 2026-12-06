"""Default settings and validation of fit and nested-protocol settings."""

import math

import torch

from spectrome.filters import normalize_config



DEFAULT_PARAMETERS = {
    "hidden_sizes": (8,), "omega_scale": 2 * math.pi * 45,
    "epochs": 100, "learning_rate": 1e-3, "seed": 7, "activation": "tanh",
    "tau_e_conditioned": False,
}


FILTERS_PARAMETERS = {"filters", "epochs", "learning_rate", "seed"}


def validate_fit_settings(model_config, training_config):
    """Check all settings before creating a model or starting any fit.

    ``model_config`` is the legacy flat MLP form or a ``filters`` config. For a
    ``filters`` config this checks structure only; each filter checks its own
    values when built.
    """
    if "filters" in model_config:
        normalize_config(model_config)
    elif set(model_config) not in ({"hidden_sizes", "omega_scale", "activation"},
                                    {"hidden_sizes", "omega_scale", "activation", "tau_e_conditioned"}):
        raise ValueError("model_config must specify hidden_sizes, omega_scale, activation, and optional tau_e_conditioned")
    if not isinstance(model_config.get("tau_e_conditioned", False), bool):
        raise ValueError("tau_e_conditioned must be a boolean")
    if set(training_config) != {"epochs", "learning_rate", "seed"}:
        raise ValueError("training_config must specify epochs, learning_rate, and seed")
    if "filters" not in model_config:
        widths = model_config["hidden_sizes"]
        if not widths or any(isinstance(size, bool) or not isinstance(size, int) or size < 1
                             for size in widths):
            raise ValueError("hidden_sizes must contain positive integer widths")
        if model_config["activation"] not in {"tanh", "sigmoid"}:
            raise ValueError("activation must be tanh or sigmoid")
        if not 0 < float(model_config["omega_scale"]) < math.inf:
            raise ValueError("omega_scale must be finite and positive (rad/s)")
    epochs = training_config["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    rate = training_config["learning_rate"]
    if isinstance(rate, bool) or not 0 < float(rate) < math.inf:
        raise ValueError("learning_rate must be finite and positive")
    seed = training_config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")


def validate_training_inputs(subjects, model_config, training_config):
    """Validate one fit before initialization or random-state changes."""
    if not subjects:
        raise ValueError("training_subjects must not be empty")
    validate_fit_settings(model_config, training_config)


def normalize_candidates(candidates, training_seed):
    if isinstance(training_seed, bool) or not isinstance(training_seed, int):
        raise ValueError("training_seed must be an integer")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a nonempty list")
    normalized = []
    seen = set()
    for candidate in candidates:
        if set(candidate) != {"candidate_id", "model_config", "training_config"}:
            raise ValueError("Each candidate must define candidate_id, model_config, and training_config")
        candidate_id = candidate["candidate_id"]
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in seen:
            raise ValueError("Candidate IDs must be unique nonempty strings")
        seen.add(candidate_id)
        model_config = candidate["model_config"]
        training_config = candidate["training_config"]
        if set(model_config) not in ({"hidden_sizes", "omega_scale", "activation"},
                                      {"hidden_sizes", "omega_scale", "activation", "tau_e_conditioned"}):
            raise ValueError(f"{candidate_id}: complete model_config is required")
        if set(training_config) != {"epochs", "learning_rate"}:
            raise ValueError(f"{candidate_id}: training_config must specify epochs and learning_rate only")
        validate_fit_settings(model_config, {**training_config, "seed": training_seed})
        if model_config.get("tau_e_conditioned", False):
            raise ValueError("Nested cross-validation does not support tau_e_conditioned models")
        normalized.append({
            "candidate_id": candidate_id,
            "model_config": {
                "hidden_sizes": list(model_config["hidden_sizes"]),
                "omega_scale": float(model_config["omega_scale"]),
                "activation": model_config["activation"],
            },
            "training_config": {
                "epochs": training_config["epochs"],
                "learning_rate": float(training_config["learning_rate"]),
            },
        })
    return normalized


def validate_nested_settings(protocol):
    """Reject missing or unsupported protocol settings before any fits."""
    required = {"outer_strategy", "inner_folds", "split_seed", "training_seed", "candidates"}
    if not required <= protocol.keys():
        raise ValueError(f"Nested protocol is missing settings: {sorted(required - protocol.keys())}")
    if protocol["outer_strategy"] not in {"leave_one_out", "leave_one_subject_out", "kfold", "grouped_kfold"}:
        raise ValueError("outer_strategy must be leave_one_subject_out or grouped_kfold")
    for name in ("split_seed", "training_seed"):
        if isinstance(protocol[name], bool) or not isinstance(protocol[name], int) or protocol[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    folds = protocol["inner_folds"]
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("inner_folds must be an integer of at least two")
    comparisons = protocol.get("declared_comparisons", [])
    if not isinstance(comparisons, list) or any(item != "selected_mlp_vs_analytical" for item in comparisons):
        raise ValueError("Supported nested contrast: selected_mlp_vs_analytical")


def validate_candidate_scores(candidates, candidate_scores, subject_ids):
    """Require one finite validation score per outer-training subject and candidate."""
    ids = list(subject_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Selection requires unique subject IDs")
    declared_ids = [candidate["candidate_id"] for candidate in candidates]
    if len(declared_ids) != len(set(declared_ids)) or set(candidate_scores) != set(declared_ids):
        raise ValueError("Every declared candidate must have exactly one score mapping")
    for candidate_id in declared_ids:
        scores = candidate_scores[candidate_id]
        if set(scores) != set(ids):
            raise ValueError(f"{candidate_id}: inner scores must cover every training subject once")
        values = [float(scores[subject_id]) for subject_id in ids]
        if any(not math.isfinite(value) or not -1 <= value <= 1 for value in values):
            raise ValueError(f"{candidate_id}: inner scores must be finite correlations")


def validate_loss(loss, epoch):
    """Stop immediately when an epoch produces a nonfinite loss."""
    if not torch.isfinite(loss):
        raise ValueError(f"Epoch {epoch}: nonfinite loss")


def validate_gradients(model, epoch):
    """Require a finite gradient for every trainable model parameter."""
    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
           for parameter in model.parameters()):
        raise ValueError(f"Epoch {epoch}: missing/nonfinite gradient")
