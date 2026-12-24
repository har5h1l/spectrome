"""Prepare the cohort, build its cache once, and load it for training.

A cache holds each subject's fixed SGM inputs: the graph eigenmodes at every
frequency, the seven fitted parameters and the measured spectra. Every run
names the exact cache file it used by SHA-256.
"""

import hashlib
import inspect
import io
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from spectrome.filters import gamma as gamma_module
from spectrome.forward import network_transfer_torch as nt

from .spectra import transform_spectra

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAMETER_NAMES = ("tau_e", "tau_i", "alpha", "speed", "gei", "gii", "tauC")
COHORT_PREPROCESSING_ID = "chronological_cohort_notebook_graph_cortical_outputs_v1"


def prepare_cohort():
    """Pair each subject's connectome, fitted parameters and MEG spectra.

    Anil confirmed the chronological subject order and the cortical alignment.
    A subject is excluded only when both its MEG and its parameters are empty.
    Spectra stay raw; the training objective transforms them.
    """
    paths = {name: DATA_DIR / name for name in (
        "individual_subjects.mat", "SCFC_opparam_individual.mat",
        "freqMEGdata.mat", "mean80_fibercount.csv", "mean80_fiberlength.csv",
    )}
    sources = {name: {"path": str(path.resolve()),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
               for name, path in paths.items()}
    connectivity = loadmat(paths["individual_subjects.mat"])["A_all_subjs_final"]
    fitted = loadmat(paths["SCFC_opparam_individual.mat"])["output"].ravel()
    meg = loadmat(paths["freqMEGdata.mat"])["freqMEGdata"].ravel()
    if connectivity.shape != (82, 82, len(meg)) or len(fitted) != len(meg):
        raise ValueError("Cohort connectivity, parameter, and MEG record counts/shapes differ")

    included, excluded = [], []
    for index, (fit, observation) in enumerate(zip(fitted, meg)):
        parameters, target = fit["param"], observation["psd"]
        if parameters.size == 0 and target.size == 0:
            excluded.append(index)
            continue
        if parameters.shape != (7, 1) or target.shape != (68, 40):
            raise ValueError(f"Record {index}: expected paired 7x1 parameters and 68x40 MEG")
        subject_id = str(observation["name"].item())
        if subject_id != str(fit["subjname"].item()):
            raise ValueError(f"Record {index}: chronological MEG and parameter names differ")
        included.append((index, subject_id, parameters, target))

    return [{
        "subject_id": subject_id,
        "brain": prepare_brain(connectivity[:, :, index]),
        "parameters": dict(zip(PARAMETER_NAMES, parameters[:, 0])),
        "empirical_meg": target.copy(),
        "observed_regions": np.arange(68),
        "mapping_verified": True,
        "provenance": {
            "alignment_basis": "Anil meeting 2026-10-05; shared chronological subject order and existing cortical ordering confirmed by Harshil",
            "sources": sources,
            "raw_meg_index": index,
            "raw_param_index": index,
            "raw_connectivity_index": index,
            "excluded_original_indices": excluded,
            "exclusion_rule": "Both MEG and fitted parameters empty; one shared inclusion rule",
            "preprocessing_id": COHORT_PREPROCESSING_ID,
            "region_preparation": "Existing notebook permutation, empty nodes, rotation, symmetry and clipping; first 68 outputs",
            "graph_nodes": 86,
            "observed_region_indices": list(range(68)),
            "distance_units": "mm",
            "distance_preparation": "Template distance; notebook get_mean_C unchanged",
            "frequency_basis": "Notebook linspace(2, 45, 40) Hz; source MEG has no stored frequency vector",
        },
    } for index, subject_id, parameters, target in included]


def prepare_brain(connectivity):
    """Apply the cohort notebook's region preparation to one 82-node connectome."""
    from spectrome.brain.Brain import Brain

    cortex_left = np.array([0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14,
                            15, 17, 16, 18, 19, 20, 21, 22, 23, 24, 25,
                            26, 27, 28, 29, 30, 31, 5, 32, 33, 9])
    subcortex_left = np.array([0, 40, 36, 39, 38, 37, 35, 34, 0])
    permutation = np.concatenate([cortex_left, cortex_left + 41,
                                  subcortex_left, subcortex_left + 35])
    empty_nodes = np.array([68, 77, 76, 85])
    C = connectivity[np.ix_(permutation, permutation)].copy()
    C[empty_nodes, :] = 0
    C[:, empty_nodes] = 0

    brain = Brain()
    brain.add_connectome(str(DATA_DIR))
    brain.connectome = C
    brain.reorder_connectome(brain.connectome, brain.distance_matrix)
    brain.bi_symmetric_c()
    brain.reduce_extreme_dir()
    # Keep the notebook's get_mean_C operation, including its index-based cap.
    D = (brain.distance_matrix + brain.distance_matrix.T) / 2
    indices = np.argsort(-D[:])
    brain.distance_matrix = np.minimum(D, indices[int(np.round(0.01 * len(indices)))])
    return brain


@torch.no_grad()
def build_cache(output_path, subjects=None, frequencies_hz=None,
                preprocessing_id=COHORT_PREPROCESSING_ID):
    """Compute every subject's graph eigenmodes and save them with the raw spectra.

    The default is the full cohort at 40 frequencies from 2 to 45 Hz. The cache
    holds no split labels; each evaluation assigns its own subject roles. An
    existing file is never replaced.
    """
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"A cache already exists: {output_path}")
    if frequencies_hz is None:
        frequencies_hz = torch.linspace(2, 45, 40, dtype=torch.float64)
    frequencies = torch.as_tensor(frequencies_hz, dtype=torch.float64)

    records = []
    for subject in prepare_cohort() if subjects is None else subjects:
        check_subject(subject)
        parameters = {name: torch.tensor(float(subject["parameters"][name]), dtype=torch.float64)
                      for name in PARAMETER_NAMES}
        graphs = [nt.prepare_graph_torch(subject["brain"], parameters, 2 * torch.pi * frequency)
                  for frequency in frequencies]
        records.append({
            "subject_id": subject["subject_id"],
            "parameters": parameters,
            "graphs": [{name: value.detach().cpu().clone() if torch.is_tensor(value) else value
                        for name, value in graph.items()} for graph in graphs],
            "empirical_meg": torch.tensor(subject["empirical_meg"], dtype=torch.float64),
            "observed_regions": torch.tensor(subject["observed_regions"], dtype=torch.long),
            "provenance": subject["provenance"],
        })

    cache = {
        "format_version": 2,
        "purpose": "training",
        "frequencies_hz": frequencies,
        "omega": 2 * torch.pi * frequencies,
        "preprocessing_id": preprocessing_id,
        "use_smalleigs": True,
        "forward_sha256": forward_source_sha256(),
        "subjects": records,
    }
    check_cache(cache)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)
    return load_cache(output_path)


def load_cache(path, sha256=None):
    """Load a cache, refusing any file but the declared one.

    The returned dictionary also holds the file's own ``sha256``, which every
    run records.
    """
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if sha256 is not None and digest != sha256:
        raise ValueError(f"The cache hash differs from the declared hash: {path}")
    cache = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    check_cache(cache)
    return {**cache, "sha256": digest}


@torch.no_grad()
def prepare_subject(subject):
    """Add the frequency-batched model terms and the transformed target.

    These never change during training. The cached subject is not modified.
    """
    terms = [nt.prepare_local_response_torch(graph, subject["parameters"])
             for graph in subject["graphs"]]
    if len({term["K"] for term in terms}) != 1:
        raise ValueError("All frequencies must use the same mode count")
    response = {key: torch.stack([term[key] for term in terms])
                for key in terms[0] if key != "K"}
    response["K"] = terms[0]["K"]
    target = transform_spectra(subject["empirical_meg"])
    norm = target.norm(dim=-1)
    if not torch.isfinite(target).all() or (norm <= 1e-12).any():
        raise ValueError("Spectral correlation requires finite, nonconstant regional spectra")
    return {**subject, "spectral_response": response,
            "transformed_target": target, "target_norm": norm}


# Input checks


def forward_source_sha256():
    """Hash the forward file and the source of ``gamma_kernel``.

    A cache is valid only for the code that built it. The analytical kernel
    comes from ``gamma_kernel``, which lives outside the forward file. The
    learnable filter classes do not affect a cache.
    """
    digest = hashlib.sha256()
    digest.update(Path(nt.__file__).read_bytes() + b"\0")
    digest.update(inspect.getsource(gamma_module.gamma_kernel).encode() + b"\0")
    return digest.hexdigest()


def check_subject(subject):
    """Check the values the forward model cannot detect as wrong."""
    subject_id = subject["subject_id"]
    if subject["mapping_verified"] is not True:
        raise ValueError(f"{subject_id}: unverified subject and region alignment")
    for name in PARAMETER_NAMES:
        value = float(subject["parameters"][name])
        if not np.isfinite(value) or (value <= 0 and name not in {"gei", "gii"}):
            raise ValueError(f"{subject_id}: invalid SGM parameter {name} = {value}")
    for name, values in (("connectome", subject["brain"].reducedConnectome),
                         ("distance matrix", subject["brain"].distance_matrix),
                         ("MEG spectra", subject["empirical_meg"])):
        if not np.isfinite(values).all() or (np.asarray(values) < 0).any():
            raise ValueError(f"{subject_id}: {name} must be finite and nonnegative")


def check_cache(cache):
    """Refuse a cache from other forward code or one whose parts do not line up."""
    if cache["format_version"] != 2:
        raise ValueError("Regenerate the data as a version 2 cache without fixed splits")
    if cache["forward_sha256"] != forward_source_sha256():
        raise ValueError("Forward source changed; rebuild the cache")
    omega = cache["omega"]
    if not torch.allclose(omega, 2 * torch.pi * cache["frequencies_hz"], atol=1e-12, rtol=1e-12):
        raise ValueError("Cache omega must match 2*pi*frequencies_hz")
    ids = [subject["subject_id"] for subject in cache["subjects"]]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Cached subject IDs must be unique nonempty strings")
    for subject in cache["subjects"]:
        subject_id, graphs, regions = subject["subject_id"], subject["graphs"], subject["observed_regions"]
        if (regions < 0).any() or (regions >= graphs[0]["eigenvectors"].shape[0]).any():
            raise ValueError(f"{subject_id}: observed_regions contains indices outside the connectome")
        if len(graphs) != len(omega) or subject["empirical_meg"].shape != (len(regions), len(omega)):
            raise ValueError(f"{subject_id}: graphs and spectra must cover every frequency")
        for graph, w in zip(graphs, omega):
            if any(not torch.isfinite(value).all() for value in graph.values() if torch.is_tensor(value)):
                raise ValueError(f"{subject_id}: prepared graph is nonfinite")
            if not torch.allclose(graph["w"], w, atol=1e-12, rtol=1e-12):
                raise ValueError(f"{subject_id}: cached graph frequency differs from omega")
