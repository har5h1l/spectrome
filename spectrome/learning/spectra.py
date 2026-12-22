"""Regional spectral prediction and the spectral-correlation objective.

The forward module owns the SGM equations. These functions select observed
regions and apply the shared loss transformation.
"""

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from spectrome.filters import normalize_config
from spectrome.forward import network_transfer_torch as nt

SCORING_ID = "mean_regional_pearson_magnitude_conv5_sqrt_floor1e-12_frequency_demean_v1"


def split_filters(filters):
    """Return ``(Fe_graph, Fe_local)`` from None, a graph tensor, or a mapping.

    A bare tensor is the graph filter, as every saved run used it. A mapping
    has the optional keys ``graph`` and ``local``; a missing or None entry
    keeps that target analytical.
    """
    if filters is None:
        return None, None
    if torch.is_tensor(filters):
        return filters, None
    if not isinstance(filters, Mapping) or set(filters) - {"graph", "local"}:
        raise ValueError("filters must be a tensor or a mapping with keys graph and local")
    return filters.get("graph"), filters.get("local")


def predict_spectra(subject, filters=None):
    """Return raw complex regional response [R, F] without computing FC.

    ``filters`` is None (analytical), a graph-filter tensor [F], or a mapping
    ``{"graph": Fe or None, "local": Fe or None}`` of tensors [F]; see
    ``split_filters``. Prepared training subjects batch frequencies; raw cached
    subjects remain supported. Only filter gradients are live in the prepared
    training path.
    """
    Fe_graph, Fe_local = split_filters(filters)
    graphs = subject["graphs"]
    for name, value in (("graph", Fe_graph), ("local", Fe_local)):
        if value is not None and (not torch.is_tensor(value) or value.shape != (len(graphs),)):
            raise ValueError(f"The {name} filter must be a tensor with shape [F]")
    given = [value for value in (Fe_graph, Fe_local) if value is not None]
    if "spectral_response" in subject:
        response = subject["spectral_response"]
        device = given[0].device if given else response["eigenvalues"].device
        response = {key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in response.items()}
        _, output = nt.evaluate_spectral_response_torch(response, Fe_graph, Fe_local)
        return output.T[subject["observed_regions"].to(device)]
    device = given[0].device if given else graphs[0]["eigenvalues"].device
    parameters = {name: value.to(device) for name, value in subject["parameters"].items()}
    predictions = []
    for index, stored_graph in enumerate(graphs):
        graph = {key: value.to(device) if torch.is_tensor(value) else value
                 for key, value in stored_graph.items()}
        graph_value = None if Fe_graph is None else Fe_graph[index]
        local_value = None if Fe_local is None else Fe_local[index]
        predictions.append(nt.evaluate_response_torch(
            graph, parameters, graph_value, Fe_local=local_value, compute_fc=False)[3])
    return torch.stack(predictions, dim=-1)[subject["observed_regions"].to(device)]

def transform_spectra(values):
    """Historical magnitude, five-bin smoothing, square root, and demeaning.

    A 1e-12 floor before sqrt gives finite gradients at zero. Record this
    numerical choice separately from exact historical replay.
    """
    magnitude = values.abs()
    kernel = magnitude.new_tensor([1, 2, 5, 2, 1]).reshape(1, 1, 5) / 11
    smoothed = F.conv1d(magnitude.unsqueeze(1), kernel, padding=2).squeeze(1)
    transformed = smoothed.clamp_min(1e-12).sqrt()
    return transformed - transformed.mean(dim=-1, keepdim=True)

def _regional_correlations(prediction, target, target_norm=None):
    """Pearson correlation over frequency for each row of ``prediction``.

    Fail on nonfinite or near-constant spectra instead of dropping regions.
    With target_norm supplied, target must already be transformed and demeaned.
    """
    x = transform_spectra(prediction)
    y = transform_spectra(target) if target_norm is None else target
    xnorm = x.norm(dim=-1)
    ynorm = y.norm(dim=-1) if target_norm is None else target_norm
    if (not torch.isfinite(x).all() or not torch.isfinite(y).all()
            or (xnorm <= 1e-12).any() or (ynorm <= 1e-12).any()):
        raise ValueError("Spectral correlation requires finite, nonconstant regional spectra")
    return (x * y).sum(dim=-1) / (xnorm * ynorm)


def spectral_correlation(prediction, target, *, target_norm=None):
    """Mean regional Pearson correlation over frequency for one subject."""
    return _regional_correlations(prediction, target, target_norm).mean()


def subject_correlation(subject, filters=None):
    """Score one prepared subject using its fixed transformed empirical target.

    prepare_spectral_subject supplies the transformed_target and target_norm.
    ``filters`` selects learned filters as in ``predict_spectra``; None selects
    the analytical baseline. Return mean regional correlation, preserving
    filter gradients.
    """
    return spectral_correlation(
        predict_spectra(subject, filters), subject["transformed_target"],
        target_norm=subject["target_norm"],
    )


def stack_subjects(subjects):
    """Stack prepared subjects so one forward call scores all of them.

    Every subject must have the same observed regions, mode count and array
    shapes. ``parameters`` holds one column [S, 1] per fitted parameter, which
    broadcasts against the frequency grid.
    """
    if not subjects:
        raise ValueError("subjects must not be empty")
    first = subjects[0]

    def shapes(subject):
        response = subject["spectral_response"]
        return {key: value.shape if torch.is_tensor(value) else value
                for key, value in (*response.items(), ("target", subject["transformed_target"]))}

    if any(not torch.equal(subject["observed_regions"], first["observed_regions"])
           or shapes(subject) != shapes(first) for subject in subjects):
        raise ValueError("Batched subjects must share observed regions, mode count and array shapes")
    return {
        "observed_regions": first["observed_regions"],
        "parameters": {
            name: torch.stack([torch.as_tensor(subject["parameters"][name]).reshape(1)
                               for subject in subjects])
            for name in first["parameters"]},
        "spectral_response": {
            key: (torch.stack([subject["spectral_response"][key] for subject in subjects])
                  if torch.is_tensor(value) else value)
            for key, value in first["spectral_response"].items()},
        "transformed_target": torch.stack([subject["transformed_target"] for subject in subjects]),
        "target_norm": torch.stack([subject["target_norm"] for subject in subjects]),
    }


def batch_correlations(batch, filters):
    """Score every subject of ``stack_subjects`` at once; return one value each.

    A filter is one kernel [F] for all subjects or one kernel per subject
    [S, F]. Each score equals ``subject_correlation`` for that subject.
    """
    Fe_graph, Fe_local = split_filters(filters)
    _, output = nt.evaluate_spectral_response_torch(batch["spectral_response"], Fe_graph, Fe_local)
    prediction = output.transpose(1, 2)[:, batch["observed_regions"]]
    return _regional_correlations(
        prediction.flatten(0, 1), batch["transformed_target"].flatten(0, 1),
        batch["target_norm"].flatten(),
    ).reshape(prediction.shape[:2]).mean(dim=1)


@torch.no_grad()
def evaluate_filter(model, subjects, omega):
    """Evaluate a fitted ``FilterSet`` for each caller-selected subject.

    Compute the shared filters once (once per subject when a filter reads
    subject values), then score each supplied subject independently against its
    measured spectrum. Return one record per subject, in input order. Pass a
    one-subject list for LOOCV or a fold's subject list for grouped validation
    or test evaluation. ``Fe_graph`` and ``Fe_local`` are None for a target left
    analytical.
    """
    if not subjects:
        raise ValueError("subjects must not be empty")
    model.eval()
    shared_filters = None if model.needs_context else model(omega)
    records = []
    for subject in subjects:
        filters = (model(omega, subject["parameters"]) if model.needs_context
                   else shared_filters)
        for target, value in filters.items():
            if value is not None and (not torch.isfinite(value.real).all()
                                      or not torch.isfinite(value.imag).all()):
                raise ValueError(f"evaluate_filter received a nonfinite {target} filter")
        analytical = predict_spectra(subject)
        learned = predict_spectra(subject, filters)
        analytical_score = spectral_correlation(
            analytical, subject["transformed_target"], target_norm=subject["target_norm"]
        ).item()
        learned_score = spectral_correlation(
            learned, subject["transformed_target"], target_norm=subject["target_norm"]
        ).item()
        records.append({
            "subject_id": subject["subject_id"],
            "analytical_prediction": analytical.detach().cpu().clone(),
            "learned_prediction": learned.detach().cpu().clone(),
            "Fe_graph": (None if filters["graph"] is None
                         else filters["graph"].detach().cpu().clone()),
            "Fe_local": (None if filters["local"] is None
                         else filters["local"].detach().cpu().clone()),
            "analytical_correlation": analytical_score,
            "learned_correlation": learned_score,
            "correlation_difference": learned_score - analytical_score,
        })
    return records


@torch.no_grad()
def dense_mlp_filters(model, model_config, subjects):
    """Evaluate continuous learned MLPs at 0.1 Hz spacing from 2 to 45 Hz."""
    configs = normalize_config(model_config)
    targets = [target for target, options in configs.items() if options["type"] == "mlp"]
    if not targets:
        return None
    hz = torch.arange(20, 451, dtype=torch.float64) / 10
    result = {"frequencies_hz": hz, **{f"Fe_{target}": {} for target in targets}}
    for subject in subjects:
        for target in targets:
            module = model.filters[target]
            values = module(hz * (2 * torch.pi), subject["parameters"])
            if not torch.isfinite(values).all():
                raise ValueError(f"Nonfinite dense {target} filter")
            result[f"Fe_{target}"][subject["subject_id"]] = values
    if model.shared_local:
        result["Fe_local"] = result["Fe_graph"]
    return result
