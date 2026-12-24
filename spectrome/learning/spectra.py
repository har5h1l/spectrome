"""Predict regional spectra and score their shape against measured MEG.

The forward module owns the SGM equations. These functions choose the observed
regions and apply the transform that the training loss uses. Subjects come from
``data.prepare_subject``.

A filter is a complex tensor with one value per frequency [F]. ``graph``
replaces the excitatory kernel in graph propagation and ``local`` replaces it
in the local response. None keeps the subject's analytical kernel.
"""

import torch
from torch.nn import functional as F

from spectrome.filters import normalize_config
from spectrome.forward import network_transfer_torch as nt

SCORING_ID = "mean_regional_pearson_magnitude_conv5_sqrt_floor1e-12_frequency_demean_v1"
LOSS_PREPROCESSING = "magnitude_conv5_sqrt_floor1e-12_demean"


def predict_spectra(subject, graph=None, local=None):
    """Return the raw complex regional response [R, F] of one subject."""
    for name, value in (("graph", graph), ("local", local)):
        if value is not None and value.shape != subject["spectral_response"]["w"].shape:
            raise ValueError(f"The {name} filter must have shape [F]")
    _, output = nt.evaluate_spectral_response_torch(subject["spectral_response"], graph, local)
    return output.T[subject["observed_regions"]]


def transform_spectra(values):
    """Magnitude, five-bin smoothing, square root and demeaning over frequency.

    The 1e-12 floor before the square root keeps gradients finite at zero.
    """
    magnitude = values.abs()
    kernel = magnitude.new_tensor([1, 2, 5, 2, 1]).reshape(1, 1, 5) / 11
    smoothed = F.conv1d(magnitude.unsqueeze(1), kernel, padding=2).squeeze(1)
    transformed = smoothed.clamp_min(1e-12).sqrt()
    return transformed - transformed.mean(dim=-1, keepdim=True)


def regional_correlations(prediction, target, target_norm):
    """Pearson r over frequency for each region [R].

    ``prediction`` is raw; ``target`` is already transformed. Fail on nonfinite
    or constant spectra instead of dropping regions.
    """
    x = transform_spectra(prediction)
    norm = x.norm(dim=-1)
    if not torch.isfinite(x).all() or (norm <= 1e-12).any():
        raise ValueError("Spectral correlation requires finite, nonconstant regional spectra")
    return (x * target).sum(dim=-1) / (norm * target_norm)


def spectral_correlation(subject, graph=None, local=None):
    """Mean regional r between one subject's predicted and measured spectra."""
    prediction = predict_spectra(subject, graph, local)
    return regional_correlations(prediction, subject["transformed_target"], subject["target_norm"]).mean()


def stack_subjects(subjects):
    """Stack prepared subjects so one forward call scores all of them.

    ``parameters`` holds one column [S, 1] per fitted parameter, which
    broadcasts against the frequency grid.
    """
    if not subjects:
        raise ValueError("subjects must not be empty")
    first = subjects[0]
    # Shape differences fail in torch.stack; these two would silently mix regions or modes.
    if any(not torch.equal(subject["observed_regions"], first["observed_regions"])
           or subject["spectral_response"]["K"] != first["spectral_response"]["K"]
           for subject in subjects):
        raise ValueError("Batched subjects must share observed regions and mode count")
    return {
        "observed_regions": first["observed_regions"],
        "parameters": {name: torch.stack([subject["parameters"][name].reshape(1) for subject in subjects])
                       for name in first["parameters"]},
        "spectral_response": {
            key: (torch.stack([subject["spectral_response"][key] for subject in subjects])
                  if torch.is_tensor(value) else value)
            for key, value in first["spectral_response"].items()},
        "transformed_target": torch.stack([subject["transformed_target"] for subject in subjects]),
        "target_norm": torch.stack([subject["target_norm"] for subject in subjects]),
    }


def batch_correlations(batch, graph=None, local=None):
    """Score every subject of ``stack_subjects`` at once and return one r each.

    A filter is one kernel [F] for all subjects or one per subject [S, F]. Each
    score equals ``spectral_correlation`` for that subject.
    """
    _, output = nt.evaluate_spectral_response_torch(batch["spectral_response"], graph, local)
    prediction = output.transpose(1, 2)[:, batch["observed_regions"]]
    scores = regional_correlations(prediction.flatten(0, 1), batch["transformed_target"].flatten(0, 1),
                                   batch["target_norm"].flatten())
    return scores.reshape(prediction.shape[:2]).mean(dim=1)


@torch.no_grad()
def evaluate_filter(model, subjects, omega):
    """Predict and score each subject with a fitted ``FilterSet``.

    Return one record per subject, in input order. ``Fe_graph`` and
    ``Fe_local`` are None for a slot left analytical.
    """
    model.eval()
    records = []
    for subject in subjects:
        filters = model(omega, subject["parameters"])
        predictions = {"analytical": predict_spectra(subject),
                       "learned": predict_spectra(subject, **filters)}
        scores = {name: regional_correlations(prediction, subject["transformed_target"],
                                              subject["target_norm"]).mean().item()
                  for name, prediction in predictions.items()}
        records.append({
            "subject_id": subject["subject_id"],
            "analytical_prediction": predictions["analytical"],
            "learned_prediction": predictions["learned"],
            "Fe_graph": filters["graph"],
            "Fe_local": filters["local"],
            "analytical_correlation": scores["analytical"],
            "learned_correlation": scores["learned"],
            "correlation_difference": scores["learned"] - scores["analytical"],
        })
    return records


@torch.no_grad()
def dense_filters(model, model_config, subjects):
    """Evaluate each learned MLP every 0.1 Hz from 2 to 45 Hz.

    Return None without an MLP: per-bin values exist only on the fitted grid.
    """
    targets = [target for target, options in normalize_config(model_config).items()
               if options["type"] == "mlp"]
    if not targets:
        return None
    hz = torch.arange(20, 451, dtype=torch.float64) / 10
    result = {"frequencies_hz": hz}
    for target in targets:
        result[f"Fe_{target}"] = {
            subject["subject_id"]: model.filters[target](hz * (2 * torch.pi), subject["parameters"])
            for subject in subjects}
    if model.shared_local:
        result["Fe_local"] = result["Fe_graph"]
    return result
