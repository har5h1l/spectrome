"""Command-line arguments, run queues, and the completed-run check."""

import hashlib
import json
from pathlib import Path

from ..paths import CONFIGS, REPO, repo_path, resolve_cache_path
from .records import source_hashes
from .settings import (
    DEFAULT_PARAMETERS, FILTERS_PARAMETERS, normalize_candidates, validate_fit_settings,
    validate_nested_settings,
)


def parse_run_arguments(argv=None):
    """Require explicit protocol, cache, and output paths for a nested launch."""
    import argparse
    parser = argparse.ArgumentParser(description="Run a fixed batch or one explicit nested evaluation.")
    parser.add_argument("--queue", type=Path, help="Fixed-run batch JSON file instead of configs/mlp_runs.json")
    parser.add_argument("--protocol", type=Path, help="Nested protocol JSON file")
    parser.add_argument("--cache-source", type=Path, help="Verified version-2 cohort cache")
    parser.add_argument("--run-dir", type=Path, help="New output directory; existing folders are refused")
    parser.add_argument("--training-runs-path", type=Path, help="Optional candidate catalog JSON file")
    arguments = parser.parse_args(argv)
    if arguments.protocol is None:
        if any((arguments.cache_source, arguments.run_dir, arguments.training_runs_path)):
            parser.error("--protocol is required with nested-run arguments")
    elif arguments.queue is not None:
        parser.error("--queue cannot be combined with --protocol")
    elif arguments.cache_source is None or arguments.run_dir is None:
        parser.error("--protocol requires --cache-source and --run-dir")
    return arguments


def validate_run_inputs(parameters, preparation, cache_source, protocol, *, training_runs_path=None):
    """Normalize settings and reject conflicting data or protocol inputs."""
    if cache_source is not None and any(value is not None for value in preparation.values()):
        raise ValueError("cache_source cannot be combined with data preparation inputs")
    if "filters" in parameters:
        if protocol is not None:
            raise ValueError("Nested cross-validation does not support filters configs")
        if training_runs_path is not None:
            raise ValueError("training_runs_path requires a nested protocol")
        validate_fit_settings(
            {"filters": parameters["filters"]},
            {key: parameters[key] for key in ("epochs", "learning_rate", "seed")},
        )
        return parameters, protocol
    parameters = {"tau_e_conditioned": False, **parameters,
                  "hidden_sizes": tuple(parameters["hidden_sizes"])}
    if not isinstance(parameters["tau_e_conditioned"], bool):
        raise ValueError("tau_e_conditioned must be a boolean")
    if protocol is not None:
        if not isinstance(protocol, dict) or cache_source is None:
            raise ValueError("Nested experiments require a protocol dictionary and cache_source")
        if parameters != DEFAULT_PARAMETERS:
            raise ValueError("Nested model and training settings belong in protocol candidates")
        if parameters["tau_e_conditioned"]:
            raise ValueError("Nested cross-validation does not support tau_e_conditioned models")
        protocol = resolve_nested_protocol(protocol, training_runs_path)
        protocol["candidates"] = normalize_candidates(protocol["candidates"], protocol["training_seed"])
        validate_nested_settings(protocol)
    elif training_runs_path is not None:
        raise ValueError("training_runs_path requires a nested protocol")
    else:
        validate_fit_settings(
            {key: parameters[key] for key in ("hidden_sizes", "omega_scale", "activation", "tau_e_conditioned")},
            {key: parameters[key] for key in ("epochs", "learning_rate", "seed")},
        )
    return parameters, protocol


def load_nested_protocol(path):
    """Load declared settings before any output folder or model is created."""
    protocol = json.loads(Path(path).read_text())
    if not isinstance(protocol, dict):
        raise ValueError("Nested protocol JSON must contain an object")
    return protocol


def load_training_runs(config_path=None):
    """Read declared batch settings without starting any run."""
    path = Path(config_path) if config_path is not None else CONFIGS / "mlp_runs.json"
    return json.loads(path.read_text())


def resolve_nested_protocol(protocol, config_path=None):
    """Snapshot selected training-run settings in declared candidate order.

    Run IDs are the JSON entries' results_dir names, not list positions or
    saved model weights. Saved analysis uses the expanded settings only.
    """
    protocol = json.loads(json.dumps(protocol, allow_nan=False))
    if "candidate_run_ids" not in protocol:
        return protocol
    if "candidates" in protocol:
        raise ValueError("Specify candidate_run_ids or explicit candidates, not both")
    run_ids = protocol.pop("candidate_run_ids")
    if (not isinstance(run_ids, list) or not run_ids
            or any(not isinstance(value, str) or not value for value in run_ids)
            or len(run_ids) != len(set(run_ids))):
        raise ValueError("candidate_run_ids must be a nonempty list of unique run names")
    entries = load_training_runs(config_path)
    by_id = {}
    for entry in entries:
        run_id = entry["results_dir"]
        if run_id in by_id:
            raise ValueError(f"Duplicate training run ID: {run_id}")
        by_id[run_id] = entry
    candidates = []
    for run_id in run_ids:
        if run_id not in by_id:
            raise ValueError(f"Unknown candidate training run: {run_id}")
        entry = by_id[run_id]
        if entry.get("evaluation") == "nested_cross_validation":
            raise ValueError(f"Candidate must be a fixed training configuration: {run_id}")
        parameters = entry.get("parameters", {})
        if parameters.get("tau_e_conditioned", False):
            raise ValueError(f"Nested candidate cannot use tau_e_conditioned: {run_id}")
        if set(parameters) not in (set(DEFAULT_PARAMETERS),
                                   set(DEFAULT_PARAMETERS) - {"tau_e_conditioned"}):
            raise ValueError(f"Candidate {run_id} must specify exactly {tuple(DEFAULT_PARAMETERS)}")
        if parameters["seed"] != protocol["training_seed"]:
            raise ValueError(f"Candidate {run_id} seed differs from protocol training_seed")
        candidates.append({
            "candidate_id": run_id,
            "model_config": {key: parameters[key] for key in
                             ("hidden_sizes", "omega_scale", "activation")},
            "training_config": {key: parameters[key] for key in ("epochs", "learning_rate")},
        })
    protocol["candidates"] = candidates
    return protocol


def queue_run_directory(experiment, root, seen):
    """Require a unique output directory contained by the batch root."""
    directory = (root / experiment["results_dir"]).resolve()
    if directory == root or not directory.is_relative_to(root) or directory in seen:
        raise ValueError(f"Results directory must be unique and inside {root}: {directory}")
    seen.add(directory)
    return directory


def _entry_cache_source(experiment):
    """Return the entry's optional verified cache, so a batch can share one cache."""
    if "cache_source" not in experiment:
        return {}
    cache_source = repo_path(experiment["cache_source"])
    if not cache_source.is_file():
        raise FileNotFoundError(f"Queue cache is missing: {cache_source}")
    return {"cache_source": cache_source}


def queue_run_arguments(experiment, directory, config_path=None):
    """Validate one queue entry and build arguments for run_experiment()."""
    if experiment.get("evaluation") == "nested_cross_validation":
        cache_source = repo_path(experiment["cache_source"])
        if not cache_source.is_file():
            raise FileNotFoundError(f"Nested queue cache is missing: {cache_source}")
        protocol = resolve_nested_protocol(experiment["protocol"], config_path)
        return {"cache_source": cache_source, "protocol": protocol}
    parameters = experiment["parameters"]
    if "filters" in parameters:
        if set(parameters) != FILTERS_PARAMETERS:
            raise ValueError(f"A filters entry specifies exactly {sorted(FILTERS_PARAMETERS)} for {directory}")
        return {**parameters, **_entry_cache_source(experiment)}
    legacy_keys = set(DEFAULT_PARAMETERS) - {"tau_e_conditioned"}
    if set(parameters) not in (legacy_keys, set(DEFAULT_PARAMETERS)):
        raise ValueError(f"Specify exactly {tuple(DEFAULT_PARAMETERS)} (tau_e_conditioned may be omitted for legacy entries) for {directory}")
    if not isinstance(parameters.get("tau_e_conditioned", False), bool):
        raise ValueError("tau_e_conditioned must be a boolean")
    return parameters


def completed_run_matches(directory, arguments):
    """Skip only complete matching runs; reject partial or conflicting runs."""
    if not directory.exists():
        return False
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if "protocol" not in arguments:
        if (config.get("evaluation", "leave_one_subject_out") != "leave_one_subject_out"
                or config.get("status") != "complete"
                or not (directory / config.get("results_path", "results.pt")).is_file()):
            raise RuntimeError(f"Existing run is incomplete; inspect it or choose a new directory: {directory}")
        model = {"activation": "tanh", "tau_e_conditioned": False,
                 **config.get("model_config", {})}
        saved = {**model, **config.get("training_config", {})}
        expected = {"tau_e_conditioned": False,
                    **{key: value for key, value in arguments.items() if key != "cache_source"}}
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Completed run settings differ from the queue: {directory}")
        from ..analysis.loading import load_loocv_run
        load_loocv_run(directory, config)
        return True
    result_path = directory / "nested_results.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    if config.get("status") != "complete" or result.get("status") != "complete":
        raise RuntimeError(f"Existing nested run is incomplete; inspect it: {directory}")
    expected_cache_hash = hashlib.sha256(arguments["cache_source"].read_bytes()).hexdigest()
    expected_source = source_hashes(REPO)
    copied_cache = resolve_cache_path(directory, config.get("cache_path", ""))
    if (config.get("protocol") != arguments["protocol"]
            or config.get("source_sha256") != expected_source
            or config.get("cache_sha256") != expected_cache_hash
            or not copied_cache.is_file()
            or hashlib.sha256(copied_cache.read_bytes()).hexdigest() != expected_cache_hash):
        raise ValueError(f"Completed nested run protocol, source, or cache differs: {directory}")
    # Saved-result verification imports checkpoint utilities from this module.
    # Load it here after the helper module has finished initializing.
    from ..analysis.nested import load_nested_run
    load_nested_run(directory, config, require_complete=True)
    return True
