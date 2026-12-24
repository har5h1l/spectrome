"""Turn an experiment config into checked runs and comparisons.

``configs/<experiment>.toml`` lists the runs to train and the comparisons to
report. A run gives only what differs from ``[defaults]``; the loader expands
it to the full settings that ``config.json`` records. Nothing is trained here.
"""

import math
from pathlib import Path
import tomllib

import torch

from spectrome.filters import build_filters, normalize_config

from .nested_cv import COMPARISON
from .records import REPO, load_config

CONFIGS = REPO / "configs"
CATALOG_KEYS = {"title", "question", "cache", "cache_sha256", "defaults", "sizes", "runs",
                "comparisons", "reference_curves"}
FIT_KEYS = {"epochs", "learning_rate", "seed"}
NESTED_KEYS = {"outer_strategy", "outer_folds", "inner_folds", "split_seed", "training_seed",
               "declared_comparisons"}
FILTER_KEYS = {
    "analytical": set(), "shared": set(),
    "mlp": {"size", "hidden_sizes", "activation", "harmonics", "tau_e", "omega_scale", "form"},
    "gamma": {"learn", "init"},
    "per_bin": {"init", "form"},
}


def load_experiment(name, only="", configs=CONFIGS):
    """Return the declared runs in order, each with its full settings.

    ``only`` keeps the runs whose ID starts with that prefix.
    """
    catalog = read_catalog(name, configs)
    entries = {}
    for run in catalog["runs"]:
        run_id = run["id"]
        if Path(run_id).is_absolute() or ".." in Path(run_id).parts:
            raise ValueError(f"Invalid run id: {run_id}")
        if any(f"{run_id}/".startswith(f"{other}/") or f"{other}/".startswith(f"{run_id}/")
               for other in entries):
            raise ValueError(f"Run IDs must differ and cannot contain one another: {run_id}")
        settings = nested_settings(run, entries, name) if "candidates" in run else loocv_settings(run, catalog)
        entries[run_id] = {"id": f"{name}/{run_id}", "cache_path": catalog["cache"],
                           "cache_sha256": catalog["cache_sha256"], **settings}
        validate_run(entries[run_id])
    selected = [entry for run_id, entry in entries.items() if run_id.startswith(only)]
    if not selected:
        raise ValueError(f"No matching runs for {name}: {only}")
    return selected


def load_comparisons(name, configs=CONFIGS):
    """Return the declared comparisons, checking that every named run is declared.

    A row names one run per label. The first label is compared with each of the
    others. Runs may come from any experiment.
    """
    comparisons = read_catalog(name, configs).get("comparisons", [])
    ids = [comparison["id"] for comparison in comparisons]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: comparison IDs must be unique")
    runs = {run for comparison in comparisons for row in comparison["rows"] for run in row["runs"]}
    declared = {entry["id"] for experiment in {run.split("/")[0] for run in runs}
                for entry in load_experiment(experiment, configs=configs)}
    if runs - declared:
        raise ValueError(f"{name}: comparisons name undeclared runs: {sorted(runs - declared)}")
    for comparison in comparisons:
        _reject_unknown(set(comparison) - {"id", "question", "labels", "rows"}, comparison["id"])
        labels = comparison["labels"]
        if not 2 <= len(set(labels)) == len(labels) <= 4:
            raise ValueError(f"{comparison['id']}: give two to four different labels")
        if any(len(row["runs"]) != len(labels) for row in comparison["rows"]):
            raise ValueError(f"{comparison['id']}: every row needs one run per label")
    return comparisons


def read_catalog(name, configs=CONFIGS):
    catalog = tomllib.loads((Path(configs) / f"{name}.toml").read_text())
    _reject_unknown(set(catalog) - CATALOG_KEYS, f"{name}: unknown catalog settings")
    # [defaults] may hold a setting that only some runs use, such as init.
    known = FIT_KEYS.union({"graph", "local"}, *FILTER_KEYS.values())
    _reject_unknown(set(catalog.get("defaults", {})) - known, f"{name}: unknown [defaults] settings")
    return catalog


def loocv_settings(run, catalog):
    """Expand one run; it may give only settings that its filter types use."""
    settings = {**catalog.get("defaults", {}), **run}
    kinds = {"graph": settings.get("graph", "mlp"), "local": settings.get("local", "analytical")}
    if not set(kinds.values()) <= set(FILTER_KEYS):
        raise ValueError(f"{run['id']}: Unknown filter in {kinds}")
    used = {"id", *kinds, *FIT_KEYS}.union(*(FILTER_KEYS[kind] for kind in kinds.values()))
    if settings.get("form") == "correction":
        used -= {"init"}  # a correction starts at zero, not at a chosen kernel
    _reject_unknown(set(run) - used, f"{run['id']}: settings this run does not use")
    # Two learned slots use the same settings but separate weights.
    filters = {slot: filter_options(kind, settings, catalog.get("sizes", {})) for slot, kind in kinds.items()}
    return {"evaluation": "leave_one_subject_out",
            "model_config": {"filters": normalize_config({"filters": filters})},
            "training_config": {key: settings[key] for key in ("epochs", "learning_rate", "seed")}}


def filter_options(kind, settings, sizes):
    """Return one slot's filter options for ``build_filters``."""
    form = {"form": settings["form"]} if "form" in settings else {}
    if kind == "gamma":
        return {"type": kind, "learn": settings["learn"], "init": settings["init"]}
    if kind == "per_bin":
        return {"type": kind, **(form if form.get("form") == "correction" else {"init": settings["init"]})}
    if kind != "mlp":
        return {"type": kind}
    if ("size" in settings) == ("hidden_sizes" in settings):
        raise ValueError("An MLP gives exactly one of size or hidden_sizes")
    if "size" in settings and settings["size"] not in sizes:
        raise ValueError(f"Unknown size: {settings['size']}")
    return {"type": kind,
            "hidden_sizes": settings["hidden_sizes"] if "hidden_sizes" in settings else sizes[settings["size"]],
            "omega_scale": settings.get("omega_scale", 2 * math.pi * 45),
            "activation": settings.get("activation", "tanh"),
            "tau_e_conditioned": settings.get("tau_e", False),
            "harmonics": settings.get("harmonics", 0), **form}


def nested_settings(run, entries, name):
    """Expand a nested run; its candidates are earlier LOOCV runs in the same file."""
    _reject_unknown(set(run) - {"id", "candidates"} - NESTED_KEYS, f"{run['id']}: settings nested CV does not use")
    candidates = []
    for candidate in run["candidates"]:
        if candidate not in entries:
            raise ValueError(f"Nested candidate must name an earlier run: {candidate}")
        training = entries[candidate]["training_config"]
        candidates.append({
            "candidate_id": f"{name}/{candidate}",
            "model_config": entries[candidate]["model_config"],
            "training_config": {"epochs": training["epochs"], "learning_rate": training["learning_rate"]},
        })
    protocol = {"declared_comparisons": [], **{key: run[key] for key in run if key in NESTED_KEYS},
                "candidates": candidates}
    return {"evaluation": "nested_cross_validation", "protocol": protocol}


def validate_run(entry):
    """Check the settings and build every filter once, before any data is loaded."""
    if entry["evaluation"] == "leave_one_subject_out":
        fits = [(entry["model_config"], entry["training_config"])]
    else:
        protocol = entry["protocol"]
        if protocol["outer_strategy"] not in {"leave_one_subject_out", "grouped_kfold"}:
            raise ValueError("outer_strategy must be leave_one_subject_out or grouped_kfold")
        if set(protocol["declared_comparisons"]) - {COMPARISON}:
            raise ValueError(f"Supported nested contrast: {COMPARISON}")
        ids = [candidate["candidate_id"] for candidate in protocol["candidates"]]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Nested CV needs unique candidates")
        fits = [(candidate["model_config"], {**candidate["training_config"], "seed": protocol["training_seed"]})
                for candidate in protocol["candidates"]]
        if any(options.get("tau_e_conditioned") or options.get("form") == "correction"
               for model_config, _ in fits for options in normalize_config(model_config).values()):
            raise ValueError("Nested cross-validation does not support tau_e_conditioned or correction models")
    for model_config, training_config in fits:
        if set(training_config) != FIT_KEYS:
            raise ValueError("training_config must specify epochs, learning_rate, and seed")
        epochs, learning_rate = training_config["epochs"], training_config["learning_rate"]
        if type(epochs) is not int or epochs < 1 or not 0 < learning_rate < math.inf:
            raise ValueError("epochs must be a positive integer and learning_rate positive")
        # One placeholder frequency is enough: no option depends on the grid.
        build_filters(model_config, torch.ones(1, dtype=torch.float64))


def is_complete(entry, run_dir):
    """Return False for a missing run; refuse one that is unfinished or has other settings."""
    if not Path(run_dir).exists():
        return False
    if not (Path(run_dir) / "config.json").is_file() or load_config(run_dir)["status"] != "complete":
        raise ValueError(f"Incomplete run: {run_dir}")
    saved = load_config(run_dir)
    for key, value in entry.items():
        recorded = saved[key]
        if key == "training_config":  # the record also names the optimizer and device
            recorded = {name: recorded[name] for name in value}
        if recorded != value:
            raise ValueError(f"The saved {key} differs from the config: {run_dir}")
    return True


def _reject_unknown(keys, message):
    if keys:
        raise ValueError(f"{message}: {sorted(keys)}")
