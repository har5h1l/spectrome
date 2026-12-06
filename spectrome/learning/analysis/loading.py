"""Load saved LOOCV runs and verify them by replaying every checkpoint."""

import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from spectrome.filters import build_filters

from ..data.data import prepare_spectral_subject
from ..paths import resolve_cache_path
from ..data.helpers import validate_training_cache
from ..spectra import SCORING_ID, evaluate_filter
from ..training.records import load_checkpoint


def load_run_config(run_dir):
    """Read the saved settings used to choose the analysis report."""
    return json.loads((Path(run_dir) / "config.json").read_text())


def load_saved_object(value):
    """Load a weights-only Torch artifact, or return an already loaded object."""
    return value if isinstance(value, dict) else torch.load(
        value, map_location="cpu", weights_only=True
    )


def _cache_values_match(left, right):
    if type(left) is not type(right):
        return False
    if torch.is_tensor(left):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _cache_values_match(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _cache_values_match(a, b) for a, b in zip(left, right)
        )
    return left == right


def load_loocv_run(run_dir, config, *, reference_cache=None):
    """Verify the cache and replay every saved fixed-configuration checkpoint."""
    run_dir = Path(run_dir)
    cache_path = resolve_cache_path(run_dir, config["cache_path"])
    if hashlib.sha256(cache_path.read_bytes()).hexdigest() != config["cache_sha256"]:
        raise ValueError("Run cache hash differs from config.json")
    results, cache, _ = validate_loocv_results(run_dir / config["results_path"], cache_path)
    if reference_cache is not None:
        validate_training_cache(reference_cache)
        matching_source = {**cache, "forward_sha256": reference_cache["forward_sha256"]}
        if not _cache_values_match(matching_source, reference_cache):
            raise ValueError(f"{run_dir.name}: historical cache inputs differ from the reference")
    else:
        validate_training_cache(cache)
    verify_loocv_checkpoints(run_dir, results, cache, config)
    return results, cache


def load_loocv_scores(run_dir, *, reference_cache=None):
    """Load verified fixed-run subject scores and their comparison provenance."""
    run_dir = Path(run_dir).resolve()
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text())
    results, cache = load_loocv_run(run_dir, config, reference_cache=reference_cache)
    subjects = {subject["subject_id"]: subject for subject in cache["subjects"]}
    if results.get("loss_preprocessing") != "magnitude_conv5_sqrt_floor1e-12_demean":
        raise ValueError(f"{run_dir.name}: unsupported saved scoring convention")
    if results.get("scoring_id", SCORING_ID) != SCORING_ID:
        raise ValueError(f"{run_dir.name}: scoring IDs differ")
    ids = list(subjects)
    region_maps = {
        subject_id: subjects[subject_id]["observed_regions"].tolist()
        for subject_id in ids
    }
    provenance = {
        "run_dir": str(run_dir),
        "cache_sha256": config["cache_sha256"],
        "preprocessing_id": cache["preprocessing_id"],
        "forward_sha256": cache["forward_sha256"],
        "frequencies_hz": cache["frequencies_hz"].tolist(),
        "subject_ids": ids,
        "observed_region_maps": region_maps,
        "scoring_id": SCORING_ID,
    }
    subject_table_path = run_dir / "tables/subject_scores.csv"
    table = {}
    has_table = subject_table_path.is_file()
    if has_table:
        with subject_table_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                subject_id = row["subject_id"]
                if subject_id in table:
                    raise ValueError(f"{run_dir.name}: duplicate subject score table row")
                table[subject_id] = row
        if set(table) != set(ids):
            raise ValueError(f"{run_dir.name}: subject score table must match the cached subject IDs")

    learned = {}
    analytical = {}
    for fold in results["folds"]:
        subject_id = fold["held_out_subject_id"]
        learned[subject_id] = float(fold["learned_correlation"])
        analytical[subject_id] = float(fold["analytical_correlation"])
        if has_table:
            if not math.isclose(float(table[subject_id]["learned_correlation"]), learned[subject_id],
                                abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError(f"{run_dir.name}: subject score table differs for {subject_id}")
            if not math.isclose(float(table[subject_id]["analytical_correlation"]), analytical[subject_id],
                                abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError(f"{run_dir.name}: analytical score table differs for {subject_id}")
    return {"learned": learned, "analytical": analytical, "provenance": provenance}


def validate_loocv_results(results, cache):
    """Match every fixed-configuration held-out prediction to its cached subject."""
    results = load_saved_object(results)
    cache = load_saved_object(cache)
    if results.get("evaluation") != "leave_one_subject_out" or cache.get("format_version") != 2:
        raise ValueError("Analysis requires LOOCV results and a version 2 cohort cache")
    if (results["preprocessing_id"] != cache["preprocessing_id"]
            or results["forward_sha256"] != cache["forward_sha256"]
            or not torch.equal(results["frequencies_hz"], cache["frequencies_hz"])):
        raise ValueError("Results and cache have different preprocessing, forward source, or frequencies")
    subjects = {subject["subject_id"]: subject for subject in cache["subjects"]}
    ids = [fold["held_out_subject_id"] for fold in results["folds"]]
    if (len(subjects) != len(cache["subjects"]) or len(ids) != len(set(ids))
            or set(ids) != set(subjects)):
        raise ValueError("Results must contain exactly one held-out fold per cached subject")
    for fold in results["folds"]:
        subject = subjects[fold["held_out_subject_id"]]
        training_ids = fold["training_subject_ids"]
        if (len(training_ids) != len(subjects) - 1
                or set(training_ids) != set(subjects) - {subject["subject_id"]}):
            raise ValueError("Fold training IDs do not match leave-one-subject-out membership")
        shape = subject["empirical_meg"].shape
        if (fold["analytical_prediction"].shape != shape
                or fold["learned_prediction"].shape != shape
                or fold["Fe_graph"].shape != cache["frequencies_hz"].shape):
            raise ValueError("Saved prediction/filter dimensions do not match the cache")
    return results, cache, subjects


@torch.no_grad()
def verify_loocv_checkpoints(run_dir, results, cache, config):
    """Reject missing weights or predictions that do not match their saved model."""
    def with_defaults(model_config):
        # Old flat configs may omit these; a filters config has no flat keys.
        return (model_config if "filters" in model_config
                else {"activation": "tanh", "tau_e_conditioned": False, **model_config})

    model_config = with_defaults(results["model_config"])
    saved_model_config = with_defaults(config["model_config"])
    if model_config != saved_model_config:
        raise ValueError("LOOCV model settings differ from config.json")
    for key in ("epochs", "learning_rate", "seed"):
        if results["training_config"][key] != config["training_config"][key]:
            raise ValueError("LOOCV training settings differ from config.json")
    subjects = {subject["subject_id"]: prepare_spectral_subject(subject)
                for subject in cache["subjects"]}
    scores = []
    for fold in results["folds"]:
        checkpoint = load_checkpoint(artifact_path(run_dir.resolve(), fold["checkpoint_path"]))
        expected = {
            "held_out_subject_id": fold["held_out_subject_id"],
            "training_subject_ids": fold["training_subject_ids"],
            "training_config": results["training_config"],
            "forward_sha256": results["forward_sha256"],
            "preprocessing_id": results["preprocessing_id"],
        }
        checkpoint_model = with_defaults(checkpoint["model_config"])
        if checkpoint_model != model_config or any(checkpoint.get(k) != v for k, v in expected.items()):
            raise ValueError("LOOCV checkpoint settings differ from the saved fold")
        model = build_filters(model_config, cache["omega"])
        model.load_checkpoint_state_dict(checkpoint["state_dict"])
        replay = evaluate_filter(model, [subjects[fold["held_out_subject_id"]]], cache["omega"])[0]
        for key in ("analytical_prediction", "learned_prediction", "Fe_graph"):
            if (fold[key].shape != replay[key].shape
                    or not torch.allclose(fold[key], replay[key], atol=1e-12, rtol=1e-12)):
                raise ValueError(f"LOOCV checkpoint replay differs for {key}")
        for key in ("analytical_correlation", "learned_correlation", "correlation_difference"):
            if not math.isclose(fold[key], replay[key], abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError(f"LOOCV checkpoint replay differs for {key}")
        scores.append(replay)
    for field, key in (("mean_analytical_correlation", "analytical_correlation"),
                       ("mean_learned_correlation", "learned_correlation"),
                       ("mean_correlation_difference", "correlation_difference")):
        expected_mean = math.fsum(row[key] for row in scores) / len(scores)
        if not math.isclose(results[field], expected_mean, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"LOOCV summary differs from replay: {field}")


def artifact_path(run_dir, relative_path):
    path = Path(relative_path)
    resolved = (run_dir / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(run_dir) or not resolved.is_file():
        raise ValueError(f"Missing or invalid run artifact: {relative_path}")
    return resolved

