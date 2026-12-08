"""Run folders, config.json records, logs, fitted weights and JSON files."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import torch


from ..paths import REPO, repo_path
from ..spectra import SCORING_ID
from ..data.helpers import validate_training_cache


RUN_FORMAT = 2
WEIGHTS_FORMAT = 1


def initialize_run(run_dir, entry):
    """Create a fresh directory and record its declared settings."""
    config = {
        "format_version": RUN_FORMAT,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preparing",
        "results_path": "results.pt",
        "weights_path": "weights.pt",
        "source_sha256": source_hashes(REPO),
        **{key: value for key, value in entry.items() if key != "completed"},
        **runtime_metadata(REPO),
    }
    if "training_config" in config:
        config["training_config"] = {**config["training_config"], "optimizer": "Adam",
                                     "device": "cpu", "dtype": "float64"}
        config["scoring_id"] = SCORING_ID
        config["selection_rule"] = "final epoch of fixed budget; no held-out selection"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_run_record(run_dir, config)
    return config


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_run_cache(config):
    """Load the explicit cache only after verifying its file identity."""
    data = repo_path(config["cache_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != config["cache_sha256"]:
        raise ValueError("Run cache hash differs from the declared hash")
    cache = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    validate_training_cache(cache)
    return cache


def prepare_run_cache(run_dir, config):
    started = time.perf_counter()
    cache = read_run_cache(config)
    config.update({
        "forward_sha256": cache["forward_sha256"],
        "subject_ids": [subject["subject_id"] for subject in cache["subjects"]],
        "n_subjects": len(cache["subjects"]),
        "frequencies_hz": cache["frequencies_hz"].tolist(),
        "preprocessing_id": cache["preprocessing_id"],
        "status": "running",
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


def record_training_complete(run_dir, config, started):
    """Record fit duration and advance to analysis."""
    key = "evaluation_seconds" if config["evaluation"] == "nested_cross_validation" else "training_seconds"
    config.update({"status": "analyzing", key: time.perf_counter() - started,
                   "weights_sha256": file_sha256(run_dir / "weights.pt")})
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


def save_torch_atomic(path, payload):
    """Publish a complete Torch artifact in one rename."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def weights_record(evaluation, cache_sha256):
    return {"format_version": WEIGHTS_FORMAT, "evaluation": evaluation,
            "cache_sha256": cache_sha256, "folds": {}}


def fitted_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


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
