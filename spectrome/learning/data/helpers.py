"""Validate paired cohort inputs and frozen graph caches."""

import hashlib
import inspect
import json
from pathlib import Path

import torch

from spectrome.filters import gamma as gamma_module
from spectrome.forward import network_transfer_torch as nt


def forward_source_sha256():
    """Hash the forward file and the source of ``gamma_kernel``.

    A frozen cache is valid only for the forward sources that built it. The
    analytical Fe comes from ``gamma_kernel``, which lives outside the forward
    file, so its source is hashed too. The rest of ``filters/`` (the learnable
    classes) does not affect a cache, so editing it keeps caches valid.
    """
    digest = hashlib.sha256()
    digest.update(Path(nt.__file__).read_bytes() + b"\0")
    digest.update(inspect.getsource(gamma_module.gamma_kernel).encode() + b"\0")
    return digest.hexdigest()


def validate_frequencies(frequencies_hz):
    """Copy and validate the frequencies used to prepare the graph cache."""
    frequencies = torch.as_tensor(
        frequencies_hz, dtype=torch.float64
    ).detach().cpu().clone()
    if frequencies.ndim != 1:
        raise ValueError("frequencies_hz must be a one-dimensional sequence")
    if frequencies.numel() < 5:
        raise ValueError("frequencies_hz must contain at least five values")
    if not torch.isfinite(frequencies).all():
        raise ValueError("frequencies_hz must contain only finite values")
    if not (frequencies > 0).all():
        raise ValueError("frequencies_hz must contain only positive values")
    if not (frequencies.diff() > 0).all():
        raise ValueError("frequencies_hz must be strictly increasing")
    return frequencies


def validate_subject_metadata(subject, purpose, seen_ids):
    """Validate one subject's ID, alignment confirmation, and provenance."""
    if not isinstance(subject, dict):
        raise ValueError("Each subject input must be a dictionary")

    subject_id = subject.get("subject_id")
    if not isinstance(subject_id, str) or not subject_id:
        raise ValueError("subject_id must be a nonempty string")
    if subject_id in seen_ids:
        raise ValueError(f"{subject_id}: duplicate subject_id")
    seen_ids.add(subject_id)

    if purpose == "training" and subject.get("mapping_verified") is not True:
        raise ValueError(f"{subject_id}: unverified subject and region alignment")

    provenance = subject.get("provenance")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError(f"{subject_id}: provenance must include source and alignment details")
    try:
        provenance = json.loads(json.dumps(provenance))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{subject_id}: provenance must contain JSON-compatible values") from error

    return subject_id, provenance


def validate_parameters(subject_id, raw_parameters):
    """Convert and validate one subject's fixed SGM parameters."""
    parameter_names = ("tau_e", "tau_i", "alpha", "speed", "gei", "gii", "tauC")
    positive_parameters = ("tau_e", "tau_i", "tauC", "alpha", "speed")
    if not isinstance(raw_parameters, dict):
        raise ValueError(f"{subject_id}: parameters must be a dictionary")

    parameters = {}
    for name in parameter_names:
        if name not in raw_parameters:
            raise ValueError(f"{subject_id}: missing SGM parameter '{name}'")
        try:
            value = torch.as_tensor(raw_parameters[name], dtype=torch.float64)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{subject_id}: SGM parameter '{name}' must be numeric") from error
        if value.numel() != 1:
            raise ValueError(f"{subject_id}: SGM parameter '{name}' must be a scalar")
        value = value.detach().cpu().clone().reshape(())
        if not torch.isfinite(value):
            raise ValueError(f"{subject_id}: SGM parameter '{name}' must be finite")
        if name in positive_parameters and not value > 0:
            raise ValueError(f"{subject_id}: SGM parameter '{name}' must be positive")
        parameters[name] = value
    return parameters


def validate_brain_matrices(subject_id, brain):
    """Check brain matrix inputs and return their tensor views."""
    if brain is None:
        raise ValueError(f"{subject_id}: missing brain with connectivity and distance matrices")
    if not hasattr(brain, "reducedConnectome"):
        raise ValueError(f"{subject_id}: brain is missing reducedConnectome")
    if not hasattr(brain, "distance_matrix"):
        raise ValueError(f"{subject_id}: brain is missing distance_matrix")

    C = torch.as_tensor(brain.reducedConnectome)
    D = torch.as_tensor(brain.distance_matrix)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"{subject_id}: reducedConnectome must be a square matrix")
    if D.shape != C.shape:
        raise ValueError(f"{subject_id}: distance_matrix must match reducedConnectome shape")
    if not torch.isfinite(C).all():
        raise ValueError(f"{subject_id}: reducedConnectome contains nonfinite values")
    if not torch.isfinite(D).all():
        raise ValueError(f"{subject_id}: distance_matrix contains nonfinite values")
    if (C < 0).any():
        raise ValueError(f"{subject_id}: reducedConnectome must be nonnegative")
    if (D < 0).any():
        raise ValueError(f"{subject_id}: distance_matrix must be nonnegative")
    return C, D


def validate_observations(subject, subject_id, n_nodes, n_frequencies):
    """Validate and copy the observed-region map and empirical spectra."""
    try:
        raw_regions = torch.as_tensor(subject["observed_regions"])
    except KeyError as error:
        raise ValueError(f"{subject_id}: missing observed_regions") from error
    if raw_regions.ndim != 1 or raw_regions.numel() == 0:
        raise ValueError(f"{subject_id}: observed_regions must be a nonempty 1-D sequence")
    regions = raw_regions.to(dtype=torch.long).detach().cpu().clone()
    if not torch.equal(raw_regions.cpu(), regions):
        raise ValueError(f"{subject_id}: observed_regions must contain integer indices")
    if regions.unique().numel() != regions.numel():
        raise ValueError(f"{subject_id}: observed_regions contains duplicate indices")
    if (regions < 0).any() or (regions >= n_nodes).any():
        raise ValueError(f"{subject_id}: observed_regions contains indices outside the connectome")

    try:
        target = torch.as_tensor(
            subject["empirical_meg"], dtype=torch.float64
        ).detach().cpu().clone()
    except KeyError as error:
        raise ValueError(f"{subject_id}: missing empirical_meg") from error
    expected_shape = (regions.numel(), n_frequencies)
    if target.shape != expected_shape:
        raise ValueError(
            f"{subject_id}: empirical_meg must have shape {expected_shape}, got {tuple(target.shape)}"
        )
    if not torch.isfinite(target).all():
        raise ValueError(f"{subject_id}: empirical_meg contains nonfinite values")
    if (target < 0).any():
        raise ValueError(f"{subject_id}: empirical_meg must be nonnegative")
    return regions, target


def validate_prepared_graph(graph, subject_id, frequency_hz):
    """Reject nonfinite values in a graph prepared for one frequency."""
    for name, value in graph.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError(
                f"{subject_id}: prepared graph field '{name}' is nonfinite "
                f"at {frequency_hz} Hz"
            )


def validate_training_cache(cache):
    """Check source identity, subject inputs, and frequency agreement before reuse.

    These are consistency checks. They do not independently establish the
    subject alignment recorded in the cache's provenance.
    """
    if cache["purpose"] != "training":
        raise ValueError("Training requires a verified training cache, not historical replay")
    if cache["format_version"] != 2:
        raise ValueError("Regenerate the data as a version 2 cache without fixed splits")
    forward_hash = forward_source_sha256()
    if forward_hash != cache["forward_sha256"]:
        raise ValueError("Forward source changed; regenerate the frozen data")
    frequencies = validate_frequencies(cache["frequencies_hz"])
    omega = cache["omega"]
    if (not torch.is_tensor(omega) or omega.shape != frequencies.shape
            or omega.dtype != frequencies.dtype or omega.device.type != "cpu"
            or not torch.allclose(omega, 2 * torch.pi * frequencies, atol=1e-12, rtol=1e-12)):
        raise ValueError("Cache omega must match 2*pi*frequencies_hz")
    if not cache.get("preprocessing_id") or not cache.get("subjects"):
        raise ValueError("Cache requires a preprocessing ID and subject records")
    seen_ids = set()
    for subject in cache["subjects"]:
        subject_id = subject.get("subject_id")
        if not isinstance(subject_id, str) or not subject_id or subject_id in seen_ids:
            raise ValueError("Cached subject IDs must be unique nonempty strings")
        seen_ids.add(subject_id)
        if not isinstance(subject.get("provenance"), dict) or not subject["provenance"]:
            raise ValueError(f"{subject_id}: cached subject requires provenance")
        parameters = validate_parameters(subject_id, subject.get("parameters"))
        graphs = subject.get("graphs", [])
        if len(graphs) != len(frequencies):
            raise ValueError(f"{subject_id}: graph count must match frequencies")
        n_nodes = graphs[0]["eigenvectors"].shape[0]
        validate_observations(subject, subject_id, n_nodes, len(frequencies))
        for index, graph in enumerate(graphs):
            validate_prepared_graph(graph, subject_id, frequencies[index].item())
            if (graph["w"].numel() != 1
                    or not torch.allclose(graph["w"], omega[index], atol=1e-12, rtol=1e-12)):
                raise ValueError(f"{subject_id}: cached graph frequency differs from omega")
            for name in ("alpha", "speed"):
                if not torch.equal(graph[name], parameters[name]):
                    raise ValueError(f"{subject_id}: {name} differs from the prepared graph")
            modes = graph["K"]
            if (isinstance(modes, bool) or not isinstance(modes, int) or not 0 < modes <= n_nodes
                    or graph["eigenvectors"].shape != (n_nodes, modes)
                    or graph["eigenvalues"].shape != (n_nodes,)):
                raise ValueError(f"{subject_id}: inconsistent cached graph dimensions")
    return forward_hash
