"""Save, load and verify a run folder.

A run folder holds ``config.json`` (settings and provenance), ``results.pt``
(held-out predictions, filters, scores and loss histories), ``weights.pt`` (the
fitted weights of every fold) and ``training.log``. Reports are written next to
them and can always be rebuilt.
"""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch

from spectrome.filters import build_filters

from .data import load_cache, prepare_subject
from .spectra import SCORING_ID, dense_filters, evaluate_filter

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
RUN_FORMAT = 2
WEIGHTS_FORMAT = 1


# Write a run


def create_run(run_dir, entry):
    """Load the declared cache, then create the folder and record the settings.

    Return the config record and the cache. A missing or changed cache leaves
    no folder behind.
    """
    started = time.perf_counter()
    cache = load_cache(REPO / entry["cache_path"], entry["cache_sha256"])
    config = {
        "format_version": RUN_FORMAT,
        "created_at_utc": _now(),
        "status": "running",
        "results_path": "results.pt",
        "weights_path": "weights.pt",
        "source_sha256": _source_hashes(),
        **entry,
        **_runtime(),
        "forward_sha256": cache["forward_sha256"],
        "subject_ids": [subject["subject_id"] for subject in cache["subjects"]],
        "n_subjects": len(cache["subjects"]),
        "frequencies_hz": cache["frequencies_hz"].tolist(),
        "preprocessing_id": cache["preprocessing_id"],
        "preparation_seconds": time.perf_counter() - started,
    }
    if entry["evaluation"] == "leave_one_subject_out":
        config["training_config"] = {**entry["training_config"], "optimizer": "Adam",
                                     "device": "cpu", "dtype": "float64"}
        config["scoring_id"] = SCORING_ID
        config["selection_rule"] = "final epoch of fixed budget; no held-out selection"
    Path(run_dir).mkdir(parents=True, exist_ok=False)
    _save_config(run_dir, config)
    return config, cache


def finish_run(run_dir, config, training_seconds):
    """Replay the saved weights, then mark the run complete."""
    nested = config["evaluation"] == "nested_cross_validation"
    config["status"] = "analyzing"
    config["evaluation_seconds" if nested else "training_seconds"] = training_seconds
    config["weights_sha256"] = _file_sha256(Path(run_dir) / "weights.pt")
    _save_config(run_dir, config)

    started = time.perf_counter()
    results = load_run(run_dir)["results"]
    config.update({"status": "complete", "analysis_seconds": time.perf_counter() - started,
                   "completed_at_utc": _now()})
    if not nested:
        config.update({key: results[key] for key in MEAN_SCORES})
    _save_config(run_dir, config)


def fail_run(run_dir, config, error):
    """Record why a run stopped; the traceback goes to its log."""
    config.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
    _save_config(run_dir, config)
    traceback.print_exc()


@contextmanager
def run_log(run_dir):
    """Copy everything printed during training to ``training.log``."""
    with (Path(run_dir) / "training.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            yield


class Tee:
    """Write to the console and the log at once."""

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


def save_torch(path, payload):
    """Replace a Torch file in one rename, so an interrupted save leaves the old one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def weights_record(evaluation, cache_sha256):
    return {"format_version": WEIGHTS_FORMAT, "evaluation": evaluation,
            "cache_sha256": cache_sha256, "folds": {}}


def fitted_state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


# Read a run


def load_config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())


def load_run(run_dir, cache=None):
    """Load a LOOCV or nested run and replay it before returning anything.

    Return ``config``, ``results``, ``folds`` (see ``held_out_folds``), the
    prepared ``subjects`` by ID and the frequency grid. Pass an already loaded
    ``cache`` to read several runs of one experiment.
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    if cache is None or cache["sha256"] != config["cache_sha256"]:
        cache = load_cache(REPO / config["cache_path"], config["cache_sha256"])
    if _file_sha256(run_dir / "weights.pt") != config["weights_sha256"]:
        raise ValueError(f"{run_dir}: the weights hash differs from config.json")
    results = torch.load(run_dir / "results.pt", map_location="cpu", weights_only=True)
    weights = torch.load(run_dir / "weights.pt", map_location="cpu", weights_only=True)

    # The config, results, weights and cache must describe the same run.
    for record in (results, weights):
        if any(record[key] != config[key] for key in ("evaluation", "cache_sha256")):
            raise ValueError(f"{run_dir}: results or weights differ from config.json")
    for key in ("forward_sha256", "preprocessing_id"):
        if not results[key] == config[key] == cache[key]:
            raise ValueError(f"{run_dir}: {key} differs between config, results and cache")
    # Nested results hold the grid as a list.
    saved_hz = torch.as_tensor(results["frequencies_hz"], dtype=torch.float64)
    if not torch.equal(saved_hz, cache["frequencies_hz"]):
        raise ValueError(f"{run_dir}: the frequencies differ between results and cache")
    if config["evaluation"] == "leave_one_subject_out" and (
            results["model_config"] != config["model_config"]
            or any(config["training_config"][key] != value for key, value in results["training_config"].items())):
        raise ValueError(f"{run_dir}: the settings in results.pt differ from config.json")

    run = {
        "id": config["id"], "config": config, "results": results,
        "folds": held_out_folds(results),
        "subjects": {subject["subject_id"]: prepare_subject(subject) for subject in cache["subjects"]},
        "frequencies_hz": cache["frequencies_hz"], "omega": cache["omega"],
    }
    verify_replay(run, weights["folds"])
    return run


def held_out_folds(results):
    """Return the fitted folds of either evaluation in one shape.

    Each fold has its number, training subjects, model settings, loss history,
    loss of the final weights and one record per held-out subject. A nested
    fold is the refit on its outer training subjects. Nested runs and the first
    LOOCV runs did not save the training score of the final weights, so their
    final loss is the last recorded one.
    """
    def last_loss(history):
        return history[-1]["train_loss_before_step"]

    if results["evaluation"] == "leave_one_subject_out":
        return [{
            "fold": fold["fold"], "training_subject_ids": fold["training_subject_ids"],
            "model_config": results["model_config"], "history": fold["history"],
            "final_loss": (1 - fold["learned_training_correlation"] if "learned_training_correlation" in fold
                           else last_loss(fold["history"])),
            "dense_filter": fold.get("dense_filter"),
            "held_out": [{"subject_id": fold["held_out_subject_id"],
                          **{key: fold[key] for key in (*PREDICTIONS, *SCORES)}}],
        } for fold in results["folds"]]
    return [{
        "fold": outer["outer_fold"], "training_subject_ids": outer["training_subject_ids"],
        "model_config": outer["outer_refit"]["model_config"],
        "history": outer["outer_refit"]["training_history"],
        "final_loss": last_loss(outer["outer_refit"]["training_history"]),
        "dense_filter": outer.get("dense_filter"),
        "held_out": [{"subject_id": row["subject_id"], **outer["subject_predictions"][row["subject_id"]],
                      **{key: row[short] for key, short in zip(SCORES, NESTED_SCORES)}}
                     for row in outer["outer_subject_records"]],
    } for outer in results["outer_folds"]]


PREDICTIONS = ("analytical_prediction", "learned_prediction", "Fe_graph", "Fe_local")
SCORES = ("analytical_correlation", "learned_correlation", "correlation_difference")
NESTED_SCORES = ("analytical_r", "learned_r", "raw_r_difference")
MEAN_SCORES = tuple(f"mean_{key}" for key in SCORES)


def verify_replay(run, weights):
    """Rebuild every fold from its weights and require the saved values at 1e-12."""
    subjects, folds, results = run["subjects"], run["folds"], run["results"]
    held_out = [row["subject_id"] for fold in folds for row in fold["held_out"]]
    if sorted(held_out) != sorted(subjects) or {fold["fold"] for fold in folds} != set(weights):
        raise ValueError(f"{run['id']}: every subject must be held out exactly once")
    for fold in folds:
        saved = weights[fold["fold"]]
        test_ids = [row["subject_id"] for row in fold["held_out"]]
        if set(fold["training_subject_ids"]) != set(subjects) - set(test_ids):
            raise ValueError(f"{run['id']}: a fold must train on every subject it does not hold out")
        if (saved["model_config"] != fold["model_config"]
                or saved["training_subject_ids"] != fold["training_subject_ids"]):
            raise ValueError(f"{run['id']}: the weights belong to another fold")
        model = build_filters(fold["model_config"], run["omega"])
        model.load_state_dict(saved["state_dict"])
        test_subjects = [subjects[subject_id] for subject_id in test_ids]
        _require_equal(fold["held_out"], evaluate_filter(model, test_subjects, run["omega"]),
                       f"{run['id']} fold {fold['fold']}")
        _require_equal(fold["dense_filter"], dense_filters(model, fold["model_config"], test_subjects),
                       f"{run['id']} fold {fold['fold']} dense filter")
    if results["evaluation"] == "leave_one_subject_out":
        rows = [row for fold in folds for row in fold["held_out"]]
        for key in SCORES:
            _require_equal(results[f"mean_{key}"], sum(row[key] for row in rows) / len(rows), f"mean {key}")


def _require_equal(saved, replayed, label):
    """Compare nested records; tensors and floats at 1e-12, everything else exactly."""
    if isinstance(saved, dict) and isinstance(replayed, dict) and saved.keys() == replayed.keys():
        for key in saved:
            _require_equal(saved[key], replayed[key], f"{label} {key}")
    elif isinstance(saved, list) and isinstance(replayed, list) and len(saved) == len(replayed):
        for left, right in zip(saved, replayed):
            _require_equal(left, right, label)
    elif torch.is_tensor(saved) and torch.is_tensor(replayed) and saved.shape == replayed.shape:
        if not torch.allclose(saved, replayed, atol=1e-12, rtol=1e-12):
            raise ValueError(f"Replay differs from the saved values: {label}")
    elif isinstance(saved, float) and isinstance(replayed, float):
        if not abs(saved - replayed) <= 1e-12:
            raise ValueError(f"Replay differs from the saved values: {label}")
    elif torch.is_tensor(saved) or torch.is_tensor(replayed) or saved != replayed:
        raise ValueError(f"Replay differs from the saved values: {label}")


# Provenance


def _save_config(run_dir, config):
    path = Path(run_dir) / "config.json"
    temporary = path.with_name("config.json.tmp")
    temporary.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_hashes():
    """Hash the training code, the forward model and the filters."""
    paths = [path for folder in ("learning", "forward", "filters")
             for path in (REPO / "spectrome" / folder).rglob("*.py")]
    return {path.relative_to(REPO).as_posix(): _file_sha256(path) for path in sorted(paths)}


def _runtime():
    """Record the source revision and the numerical runtime."""
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=REPO, text=True, check=True,
                              capture_output=True).stdout.strip()

    try:
        commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit, dirty = None, None
    return {"torch_version": str(torch.__version__), "torch_threads": torch.get_num_threads(),
            "device": "cpu", "dtype": "float64", "git_commit": commit, "git_dirty": dirty}
