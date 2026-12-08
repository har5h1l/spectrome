"""One TOML entry per experiment; expand settings without fitting."""

import math
from pathlib import Path
import tomllib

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
    if config["cache"] != COHORT_CACHE.relative_to(REPO).as_posix():
        raise ValueError("Experiment must use the canonical cohort cache")
    cache = Path(repo) / config["cache"]
    digest = config["cache_sha256"]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("Experiment cache SHA-256 must be a lowercase hex digest")
    if verify_cache and file_sha256(cache) != digest:
        raise ValueError("Experiment cache hash differs from the declared hash")
    defaults = config.get("defaults", {})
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
        unknown = set(run) - RUN_KEYS
        if unknown:
            raise ValueError(f"{run_id}: unknown run settings {sorted(unknown)}")
        entry = {"id": f"{name}/{run_id}", "completed": _is_complete(Path(results) / name / run_id),
                 "cache_path": config["cache"], "cache_sha256": config["cache_sha256"]}
        if "candidates" in run:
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
            entry["model_config"] = {"filters": normalize_config({"filters": _filters(settings, sizes)})}
            entry["training_config"] = {key: settings[key] for key in ("epochs", "learning_rate", "seed")}
            validate_fit_settings(entry["model_config"], entry["training_config"])
            by_id[run_id] = entry
        if only is None or run_id.startswith(only):
            expanded.append(entry)
    if not expanded:
        raise ValueError(f"No matching runs for {name}: {only}")
    return expanded


# Settings a [[runs]] entry (or [defaults]) may give.
NESTED_KEYS = ("outer_strategy", "outer_folds", "inner_folds", "split_seed", "training_seed",
               "declared_comparisons")
RUN_KEYS = {"id", "epochs", "learning_rate", "seed", "graph", "local", "size", "hidden_sizes",
            "activation", "harmonics", "tau_e", "omega_scale", "learn", "init", "candidates",
            *NESTED_KEYS}


def _is_complete(directory):
    record = directory / "config.json"
    if not record.is_file():
        return False
    from ..analysis.loading import load_run_config
    return load_run_config(directory).get("status") == "complete"


def _graph_filter(settings, sizes):
    kind = settings.get("graph", "mlp")
    if kind == "mlp":
        if ("size" in settings) == ("hidden_sizes" in settings):
            raise ValueError("An MLP gives exactly one of size or hidden_sizes")
        hidden = sizes[settings["size"]] if "size" in settings else settings["hidden_sizes"]
        return {"type": "mlp", "hidden_sizes": list(hidden),
                "omega_scale": settings.get("omega_scale", 2 * math.pi * 45),
                "activation": settings.get("activation", "tanh"),
                "tau_e_conditioned": settings.get("tau_e", False),
                "harmonics": settings.get("harmonics", 0)}
    if kind == "gamma":
        return {"type": "gamma", "learn": list(settings["learn"]), "init": dict(settings["init"])}
    if kind == "per_bin":
        return {"type": "per_bin", "init": dict(settings["init"])}
    raise ValueError(f"Unknown graph filter: {kind}")


def _filters(settings, sizes):
    graph = _graph_filter(settings, sizes)
    local = settings.get("local", "analytical")
    if local == "analytical":
        return {"graph": graph, "local": {"type": "analytical"}}
    if local == "shared":
        return {"graph": graph, "local": {"type": "shared"}}
    if local == "mlp":
        if graph["type"] != "mlp":
            raise ValueError("A separate local MLP needs a graph MLP")
        return {"graph": graph, "local": dict(graph)}
    raise ValueError(f"Unknown local filter: {local}")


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


def validate_launch(entry, omega):
    """Check filter values on the actual cache grid before optimization."""
    if entry["evaluation"] == "nested_cross_validation":
        for candidate in entry["protocol"]["candidates"]:
            build_filters(candidate["model_config"], omega)
        return
    validate_fit_settings(entry["model_config"], entry["training_config"])
    build_filters(entry["model_config"], omega)
