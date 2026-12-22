"""One TOML entry per experiment; expand settings without fitting."""

import math
from pathlib import Path
import tomllib

import torch

from spectrome.filters import build_filters, normalize_config

from ..paths import COHORT_CACHE, CONFIGS, REPO, RESULTS
from .records import file_sha256
from .settings import normalize_candidates, validate_fit_settings, validate_nested_settings


def load_experiment(name, *, configs=CONFIGS, repo=REPO, results=RESULTS, only=None,
                    verify_cache=True):
    """Expand declared runs in order, resolving paths and pinning their cache.

    A run is ``completed`` when its results folder holds a complete record;
    the catalog never records completion itself.
    """
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("Experiment name must be a single path component")
    config = tomllib.loads((Path(configs) / f"{name}.toml").read_text())
    _reject_unknown(set(config) - CATALOG_KEYS, f"{name}: unknown catalog settings")
    if config["cache"] != COHORT_CACHE.relative_to(REPO).as_posix():
        raise ValueError("Experiment must use the canonical cohort cache")
    cache = Path(repo) / config["cache"]
    digest = config["cache_sha256"]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("Experiment cache SHA-256 must be a lowercase hex digest")
    if verify_cache and file_sha256(cache) != digest:
        raise ValueError("Experiment cache hash differs from the declared hash")
    defaults = config.get("defaults", {})
    _reject_unknown(set(defaults) - DEFAULT_KEYS, f"{name}: unknown [defaults] settings")
    sizes = config.get("sizes", {})
    seen = set()
    by_id = {}
    expanded = []
    for run in config["runs"]:
        run_id = run["id"]
        path = Path(run_id)
        if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != run_id:
            raise ValueError(f"Invalid run id: {run_id}")
        if run_id in seen:
            raise ValueError(f"Duplicate run id: {run_id}")
        if any(run_id.startswith(other + "/") or other.startswith(run_id + "/") for other in seen):
            raise ValueError(f"Run IDs cannot contain one another: {run_id}")
        seen.add(run_id)
        entry = {"id": f"{name}/{run_id}", "completed": _is_complete(Path(results) / name / run_id),
                 "cache_path": config["cache"], "cache_sha256": config["cache_sha256"]}
        if "candidates" in run:
            _reject_unknown(set(run) - {"id", "candidates", *NESTED_KEYS},
                            f"{run_id}: settings nested cross-validation does not use")
            entry["evaluation"] = "nested_cross_validation"
            protocol = {key: run[key] for key in NESTED_KEYS}
            protocol["candidates"] = [_candidate(name, by_id, candidate) for candidate in run["candidates"]]
            validate_nested_settings(protocol)
            protocol["candidates"] = normalize_candidates(protocol["candidates"],
                                                          protocol["training_seed"])
            entry["protocol"] = protocol
        else:
            entry["evaluation"] = "leave_one_subject_out"
            settings = {**defaults, **run}
            _reject_unknown(set(run) - _used_keys(settings), f"{run_id}: settings this run does not use")
            entry["model_config"] = {"filters": normalize_config({"filters": _filters(settings, sizes)})}
            entry["training_config"] = {key: settings[key] for key in ("epochs", "learning_rate", "seed")}
            by_id[run_id] = entry
        validate_launch(entry)
        if only is None or run_id.startswith(only):
            expanded.append(entry)
    if not expanded:
        raise ValueError(f"No matching runs for {name}: {only}")
    return expanded


# Settings each part of a catalog may give. A run may give only settings it uses;
# [defaults] may also hold a setting that only some runs use.
CATALOG_KEYS = {"title", "question", "cache", "cache_sha256", "defaults", "sizes", "runs"}
NESTED_KEYS = ("outer_strategy", "outer_folds", "inner_folds", "split_seed", "training_seed",
               "declared_comparisons")
FIT_KEYS = {"epochs", "learning_rate", "seed", "graph", "local"}
FILTER_KEYS = {
    "analytical": set(), "shared": set(),
    "mlp": {"size", "hidden_sizes", "activation", "harmonics", "tau_e", "omega_scale", "form"},
    "gamma": {"learn", "init"},
    "per_bin": {"init", "form"},
}
DEFAULT_KEYS = FIT_KEYS.union(*FILTER_KEYS.values())


def _reject_unknown(keys, message):
    if keys:
        raise ValueError(f"{message}: {sorted(keys)}")


def _slot_kinds(settings):
    return {"graph": settings.get("graph", "mlp"), "local": settings.get("local", "analytical")}


def _used_keys(settings):
    """Return the settings that change a run with these filter types and form."""
    used = {"id", *FIT_KEYS}
    for kind in _slot_kinds(settings).values():
        if kind not in FILTER_KEYS:
            raise ValueError(f"Unknown filter: {kind}")
        keys = FILTER_KEYS[kind]
        # A correction starts at zero, so only the free form has a starting kernel.
        used |= keys - {"init"} if settings.get("form") == "correction" and kind == "per_bin" else keys
    return used


def _is_complete(directory):
    record = directory / "config.json"
    if not record.is_file():
        return False
    from ..analysis.loading import load_run_config
    return load_run_config(directory).get("status") == "complete"


def _filter(kind, settings, sizes):
    """Expand one slot's filter type with the run's settings for that type."""
    if kind in {"analytical", "shared"}:
        return {"type": kind}
    form = settings.get("form", "free")
    if kind == "mlp":
        if ("size" in settings) == ("hidden_sizes" in settings):
            raise ValueError("An MLP gives exactly one of size or hidden_sizes")
        if "size" in settings and settings["size"] not in sizes:
            raise ValueError(f"Unknown size: {settings['size']}")
        hidden = sizes[settings["size"]] if "size" in settings else settings["hidden_sizes"]
        options = {"hidden_sizes": list(hidden),
                   "omega_scale": settings.get("omega_scale", 2 * math.pi * 45),
                   "activation": settings.get("activation", "tanh"),
                   "tau_e_conditioned": settings.get("tau_e", False),
                   "harmonics": settings.get("harmonics", 0)}
    elif kind == "gamma":
        options = {"learn": list(settings["learn"]), "init": dict(settings["init"])}
    elif kind == "per_bin":
        options = {} if form == "correction" else {"init": dict(settings["init"])}
    else:
        raise ValueError(f"Unknown filter: {kind}")
    return {"type": kind, **options, **({} if form == "free" else {"form": form})}


def _filters(settings, sizes):
    """Expand both slots. Two learned slots use the same settings."""
    return {slot: _filter(kind, settings, sizes) for slot, kind in _slot_kinds(settings).items()}


def _candidate(name, by_id, run_id):
    """A nested-CV candidate is an earlier LOOCV run in the same catalog."""
    if run_id not in by_id:
        raise ValueError(f"Nested candidate must name an earlier run: {run_id}")
    entry = by_id[run_id]
    return {"candidate_id": f"{name}/{run_id}", "model_config": entry["model_config"],
            "training_config": {key: entry["training_config"][key]
                                for key in ("epochs", "learning_rate")}}


def verify_completed(entry, root=RESULTS):
    """Refuse incomplete or conflicting records and replay valid saved weights."""
    from ..analysis.loading import load_loocv_run, load_run_config
    from ..analysis.nested import load_nested_run

    directory = Path(root) / entry["id"]
    if not (directory / "config.json").is_file():
        raise ValueError(f"Incomplete run: {directory}")
    saved = load_run_config(directory)
    if saved.get("status") != "complete":
        raise ValueError(f"Incomplete run: {directory}")
    keys = ("id", "evaluation", "cache_path", "cache_sha256")
    if any(saved.get(key) != entry[key] for key in keys):
        raise ValueError(f"Completed run identity differs: {directory}")
    if entry["evaluation"] == "nested_cross_validation":
        if saved["protocol"] != entry["protocol"]:
            raise ValueError(f"Nested protocol differs: {directory}")
    elif (saved["model_config"] != entry["model_config"] or any(
            saved["training_config"].get(key) != value for key, value in entry["training_config"].items())):
        raise ValueError(f"Completed settings differ: {directory}")
    for filename in ("results.pt", "weights.pt", "summary.md", "tables/training_history.csv",
                     "figures/summary/held_out_scores.png", "figures/summary/training_curves.png",
                     "figures/summary/spectra_across_subjects.png", "figures/summary/spectra_by_region.png"):
        if not (directory / filename).is_file():
            raise ValueError(f"Missing completed run artifact: {directory / filename}")
    if entry["evaluation"] == "nested_cross_validation":
        results, _ = load_nested_run(directory, saved, require_complete=True)
        tables = ["outer_subject_scores", "candidate_selection", "inner_subject_scores"]
        folds = results["outer_folds"]
        if any(fold.get("inner_training_history") for fold in folds):
            tables.append("inner_training_history")
    else:
        results, _ = load_loocv_run(directory, saved)
        tables = ["subject_scores", "region_scores", "filter_values"]
        folds = results["folds"]
    if any(fold.get("dense_filter") for fold in folds):
        tables.append("dense_filter_values")
    for table in tables:
        if not (directory / "tables" / f"{table}.csv").is_file():
            raise ValueError(f"Missing completed run table: {directory} {table}")
    return directory


def validate_launch(entry):
    """Check the fit settings and build every filter once, without the cache.

    One placeholder frequency is enough: no option's validity depends on the grid.
    """
    omega = torch.ones(1, dtype=torch.float64)
    if entry["evaluation"] == "nested_cross_validation":
        for candidate in entry["protocol"]["candidates"]:
            build_filters(candidate["model_config"], omega)
        return
    validate_fit_settings(entry["model_config"], entry["training_config"])
    build_filters(entry["model_config"], omega)
