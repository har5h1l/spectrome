"""Run folders, config.json records, logs, checkpoints and JSON files."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import torch

from spectrome.filters import normalize_config

from ..paths import REPO, RESULTS, repo_relative, resolve_cache_path
from ..spectra import SCORING_ID
from ..data.data import generate_training_data
from ..data.helpers import validate_training_cache


RUN_CACHE = "cache/cohort.pt"  # run-relative path when a run prepares its own cache


def model_family(parameters, protocol=None):
    """Results folder family for a run: ``mlp``, ``gamma``, ``per_bin``, or ``<type>/local``."""
    if protocol is not None or "filters" not in parameters:
        return "mlp"
    targets = normalize_config({"filters": parameters["filters"]})
    if targets["graph"]["type"] != "analytical":
        return targets["graph"]["type"]
    return f"{targets['local']['type']}/local"


def initialize_run(run_dir, parameters, protocol, cache_source):
    """Create a unique run directory and its initial settings record.

    Without ``run_dir`` the run goes to ``results/<family>/<timestamped name>``.
    """
    repo = REPO
    if run_dir is None:
        timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d_%H%M%S_%f")
        name = (f"nested_cv_{timestamp}" if protocol is not None
                else f"loocv_{timestamp}_seed{parameters['seed']}")
        run_dir = RESULTS / model_family(parameters, protocol) / name
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    if protocol is None:
        config = create_run_record(repo, **parameters)
    else:
        config = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "preparing", "evaluation": "nested_cross_validation",
            "format_version": 1, "protocol": protocol,
            "cache_path": repo_relative(cache_source),
            "results_path": "nested_results.json", "source_sha256": source_hashes(repo),
        }
        config.update(runtime_metadata(repo))
    save_run_record(run_dir, config)
    return run_dir, config


def prepare_run_cache(run_dir, config, preparation, cache_source):
    """Prepare a run cache or reference a shared one, then record provenance and status.

    A shared ``cache_source`` is not copied: ``cache_path`` records where it is
    (repository-relative when inside the repository) and ``cache_sha256`` pins it.
    """
    started = time.perf_counter()
    if cache_source is None:
        config["cache_path"] = RUN_CACHE
        cache_path = Path(run_dir) / RUN_CACHE
        cache = generate_training_data(
            preparation["subjects"], preparation["frequencies_hz"], cache_path,
            data_dir=preparation["data_dir"], preprocessing_id=preparation["preprocessing_id"],
        )
        cache_bytes = cache_path.read_bytes()
    else:
        config["cache_path"] = repo_relative(cache_source)
        cache_bytes = resolve_cache_path(run_dir, config["cache_path"]).read_bytes()
        cache = torch.load(io.BytesIO(cache_bytes), map_location="cpu", weights_only=True)
        validate_training_cache(cache)
    nested = config.get("evaluation") == "nested_cross_validation"
    config.update({
        "cache_sha256": hashlib.sha256(cache_bytes).hexdigest(),
        "forward_sha256": cache["forward_sha256"],
        "subject_ids": [subject["subject_id"] for subject in cache["subjects"]],
        "n_subjects": len(cache["subjects"]),
        "frequencies_hz": cache["frequencies_hz"].tolist(),
        "preprocessing_id": cache["preprocessing_id"],
        "status": "running" if nested else "training",
        "preparation_seconds": time.perf_counter() - started,
    })
    save_run_record(run_dir, config)
    return cache


def runtime_metadata(repo):
    """Record the same source revision and numerical runtime for either procedure."""
    record = {
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "device": "cpu", "dtype": "float64",
    }
    try:
        record["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        record["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo,
            text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        record["git_commit"], record["git_dirty"] = None, None
    return record


def source_hashes(repo):
    """Hash the training code, the forward model and the filter sources."""
    paths = sorted({
        *Path(repo, "spectrome/learning").rglob("*.py"),
        *Path(repo, "spectrome/forward").rglob("*.py"),
        *Path(repo, "spectrome/filters").rglob("*.py"),
    })
    return {
        str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def create_run_record(repo, *, hidden_sizes=None, omega_scale=None,
                      activation=None, epochs, learning_rate, seed,
                      tau_e_conditioned=False, filters=None):
    """Capture settings and provenance for a new fixed-configuration LOOCV run.

    Give ``filters`` (the ``filters`` config) or the flat MLP settings.
    """
    repo = Path(repo).resolve()
    model_config = ({"filters": filters} if filters is not None else
                    {"hidden_sizes": list(hidden_sizes), "omega_scale": float(omega_scale),
                     "activation": activation, "tau_e_conditioned": tau_e_conditioned})
    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preparing",
        "evaluation": "leave_one_subject_out",
        "cache_path": RUN_CACHE,
        "results_path": "results.pt",
        "checkpoint_dir": "checkpoints",
        "model_config": model_config,
        "training_config": {"epochs": epochs, "learning_rate": learning_rate,
                            "seed": seed, "optimizer": "Adam",
                            "device": "cpu", "dtype": "float64"},
        "selection_rule": "final epoch of fixed budget; no held-out selection",
        "scoring_id": SCORING_ID,
        "source_sha256": source_hashes(repo),
        "plot_region_policy": "First, middle and last observed rows for every held-out subject",
    }
    record.update(runtime_metadata(repo))
    return record


def record_training_complete(run_dir, config, started):
    """Record fit duration and advance to analysis."""
    key = "evaluation_seconds" if config["evaluation"] == "nested_cross_validation" else "training_seconds"
    config.update({"status": "analyzing", key: time.perf_counter() - started})
    save_run_record(run_dir, config)


def record_run_complete(run_dir, config, started, results):
    """Record successful analysis and the existing fixed-run score summary."""
    config.update({
        "status": "complete", "analysis_seconds": time.perf_counter() - started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    if config["evaluation"] == "leave_one_subject_out":
        for key in ("mean_analytical_correlation", "mean_learned_correlation",
                    "mean_correlation_difference"):
            config[key] = results[key]
    save_run_record(run_dir, config)


def record_run_failure(run_dir, config, error):
    """Preserve failed-run status and the exception traceback in its log."""
    import traceback
    config.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
    save_run_record(run_dir, config)
    traceback.print_exc()


@contextmanager
def run_log(run_dir):
    """Retain stdout and stderr for either training procedure."""
    with (Path(run_dir) / "training.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            yield


class Tee:
    """Keep progress visible while retaining it in the run log."""

    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.log.flush()


def save_checkpoint(path, payload):
    """Save a checkpoint payload; callers supply detached CPU tensors."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def save_fold_checkpoint(path, metadata, fold, state_dict):
    """Save one fold's settings, predictions, and fitted weights."""
    return save_checkpoint(path, {
        **metadata,
        **fold,
        "state_dict": {
            name: value.detach().cpu().clone() for name, value in state_dict.items()
        },
    })


def load_checkpoint(path):
    """Load a CPU checkpoint without allowing arbitrary pickle globals."""
    return torch.load(path, map_location="cpu", weights_only=True)


def load_fold_checkpoint(results_path, fold):
    """Load a checkpoint using its saved absolute or run-relative path."""
    path = Path(fold["checkpoint_path"])
    if not path.is_absolute():
        path = Path(results_path).resolve().parent / path
    return load_checkpoint(path)


def save_run_record(run_dir, record):
    """Atomically replace the run's config.json record."""
    run_dir = Path(run_dir)
    save_json_atomic(run_dir / "config.json", record)


def save_json_atomic(path, value):
    """Write a JSON record atomically without allowing non-finite values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
