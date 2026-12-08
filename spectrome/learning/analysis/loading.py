"""Validate saved run identity and replay fitted filters."""

import csv
import json
import math
from pathlib import Path

import torch

from spectrome.filters import build_filters

from ..data.data import prepare_spectral_subject
from ..spectra import SCORING_ID, dense_mlp_filters, evaluate_filter
from ..training.records import RUN_FORMAT, WEIGHTS_FORMAT, file_sha256, read_run_cache


def load_run_config(run_dir):
    """Read the saved settings used to choose the analysis report."""
    return json.loads((Path(run_dir) / "config.json").read_text())


def load_saved_object(value):
    """Load a weights-only Torch artifact, or return an already loaded object."""
    return value if isinstance(value, dict) else torch.load(
        value, map_location="cpu", weights_only=True
    )


def load_run_weights(run_dir, config, fold_numbers):
    """Verify file identity, format, evaluation and exact fold coverage."""
    path = Path(run_dir) / "weights.pt"
    if file_sha256(path) != config["weights_sha256"]:
        raise ValueError("Run weights hash differs from config.json")
    record = load_saved_object(path)
    if (record.get("format_version") != WEIGHTS_FORMAT
            or record.get("evaluation") != config["evaluation"]
            or record.get("cache_sha256") != config["cache_sha256"]
            or len(fold_numbers) != len(record["folds"])
            or set(fold_numbers) != set(record["folds"])):
        raise ValueError("Run weights do not match evaluation, cache or folds")
    return record["folds"]


def load_loocv_run(run_dir, config):
    """Verify the cache and replay saved fixed-configuration weights."""
    run_dir = Path(run_dir)
    cache = read_run_cache(config)
    results, _, _ = validate_loocv_results(run_dir / "results.pt", cache)
    if (config.get("format_version") != RUN_FORMAT
            or config["evaluation"] != results["evaluation"]
            or config["cache_sha256"] != results["cache_sha256"]
            or config["forward_sha256"] != results["forward_sha256"]
            or config["subject_ids"] != [s["subject_id"] for s in cache["subjects"]]):
        raise ValueError("LOOCV configuration, results and cache identities differ")
    verify_loocv_weights(run_dir, results, cache, config)
    return results, cache


def load_loocv_scores(run_dir):
    """Load verified fixed-run subject scores and comparison provenance."""
    run_dir = Path(run_dir).resolve()
    config = load_run_config(run_dir)
    results, cache = load_loocv_run(run_dir, config)
    subjects = {subject["subject_id"]: subject for subject in cache["subjects"]}
    if results.get("loss_preprocessing") != "magnitude_conv5_sqrt_floor1e-12_demean":
        raise ValueError(f"{run_dir.name}: unsupported saved scoring convention")
    if results.get("scoring_id") != SCORING_ID:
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
    if (results.get("evaluation") != "leave_one_subject_out"
            or results.get("format_version") != RUN_FORMAT or cache.get("format_version") != 2):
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
                or any(fold[key] is not None and fold[key].shape != cache["frequencies_hz"].shape
                       for key in ("Fe_graph", "Fe_local"))):
            raise ValueError("Saved prediction/filter dimensions do not match the cache")
    return results, cache, subjects


def verify_values(actual, expected, label):
    """Compare saved predictions and filter tensors at replay tolerance."""
    if actual is None and expected is None:
        return
    if (not torch.is_tensor(actual) or not torch.is_tensor(expected)
            or actual.shape != expected.shape
            or not torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)):
        raise ValueError(f"Fitted weight replay differs for {label}")


def verify_dense(saved, expected):
    if saved is None and expected is None:
        return
    if not isinstance(saved, dict) or expected is None or saved.keys() != expected.keys():
        raise ValueError("Dense filter keys differ from replay")
    verify_values(saved["frequencies_hz"], expected["frequencies_hz"], "dense frequencies")
    for target in expected.keys() - {"frequencies_hz"}:
        if saved[target].keys() != expected[target].keys():
            raise ValueError("Dense filter subject IDs differ from replay")
        for subject_id, values in expected[target].items():
            verify_values(saved[target][subject_id], values, f"dense {target} for {subject_id}")


@torch.no_grad()
def verify_loocv_weights(run_dir, results, cache, config):
    model_config = results["model_config"]
    if model_config != config["model_config"]:
        raise ValueError("LOOCV model settings differ from config.json")
    for key in ("epochs", "learning_rate", "seed", "optimizer"):
        if results["training_config"][key] != config["training_config"][key]:
            raise ValueError("LOOCV training settings differ from config.json")
    subjects = {subject["subject_id"]: prepare_spectral_subject(subject)
                for subject in cache["subjects"]}
    weights = load_run_weights(run_dir, config, [fold["fold"] for fold in results["folds"]])
    scores = []
    for fold in results["folds"]:
        record = weights[fold["fold"]]
        held_out = fold["held_out_subject_id"]
        if (record["held_out_subject_id"] != held_out
                or record["training_subject_ids"] != fold["training_subject_ids"]
                or record["model_config"] != model_config):
            raise ValueError("LOOCV weights do not match saved fold identity")
        model = build_filters(model_config, cache["omega"])
        model.load_state_dict(record["state_dict"])
        replay = evaluate_filter(model, [subjects[held_out]], cache["omega"])[0]
        for key in ("analytical_prediction", "learned_prediction", "Fe_graph", "Fe_local"):
            verify_values(fold[key], replay[key], key)
        for key in ("analytical_correlation", "learned_correlation", "correlation_difference"):
            if not math.isclose(fold[key], replay[key], abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError(f"LOOCV weight replay differs for {key}")
        verify_dense(fold.get("dense_filter"), dense_mlp_filters(model, model_config, [subjects[held_out]]))
        scores.append(replay)
    for field, key in (("mean_analytical_correlation", "analytical_correlation"),
                       ("mean_learned_correlation", "learned_correlation"),
                       ("mean_correlation_difference", "correlation_difference")):
        expected_mean = math.fsum(row[key] for row in scores) / len(scores)
        if not math.isclose(results[field], expected_mean, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"LOOCV summary differs from replay: {field}")

