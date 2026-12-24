"""Run folders, exported tables, figures and replay on bounded test fixtures."""

import csv
import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import matplotlib.pyplot as plt

from spectrome.learning import run
from spectrome.learning.analysis.report import RUN_FIGURES, report_run
from spectrome.learning.data import load_cache
from spectrome.learning.records import load_config, load_run


@pytest.fixture
def run_dir(run_entry, tmp_path):
    return run.run_one(run_entry, tmp_path)


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _assert_figures(run_dir):
    assert {path.stem for path in (run_dir / "figures/summary").glob("*.png")} == set(RUN_FIGURES)
    assert not plt.get_fignums()


def test_run_and_report_match_saved_held_out_results(run_entry, run_dir, tmp_path):
    config = load_config(run_dir)
    assert config["status"] == "complete" and config["n_subjects"] == 3
    assert config["cache_path"] == run_entry["cache_path"]
    assert "fold=3/3" in (run_dir / "training.log").read_text()
    with pytest.raises(FileExistsError):
        run.run_one(run_entry, tmp_path)

    report_run(run_dir)
    _assert_figures(run_dir)
    assert "Subjects improved" in (run_dir / "summary.md").read_text()
    results = torch.load(run_dir / "results.pt", weights_only=True)
    tables = {path.stem: _rows(path) for path in (run_dir / "tables").glob("*.csv")}
    subjects, regions = tables["subject_scores"], tables["region_scores"]
    assert len(subjects) == 3 and len(regions) == 3 * 68
    assert len(tables["training_history"]) == 3 * 2 and len(tables["filter_values"]) == 3 * 5
    assert len(tables["dense_filter_values"]) == 3 * 431
    for row, fold in zip(subjects, results["folds"]):
        assert row["subject_id"] == fold["held_out_subject_id"]
        for key in ("learned_training_correlation", "analytical_training_correlation",
                    "learned_correlation", "analytical_correlation"):
            assert float(row[key]) == pytest.approx(fold[key])
        regional = [float(r["learned_correlation"]) for r in regions if r["subject_id"] == row["subject_id"]]
        assert np.mean(regional) == pytest.approx(float(row["learned_correlation"]))
    value = results["folds"][0]["Fe_graph"][0]
    first = tables["filter_values"][0]
    assert float(first["learned_real"]) == pytest.approx(value.real.item())
    assert float(first["learned_imaginary"]) == pytest.approx(value.imag.item())
    assert float(first["learned_magnitude"]) == pytest.approx(value.abs().item())


@pytest.mark.parametrize("damage, message", [
    ("score", "Replay differs"),
    ("duplicate_folds", "exactly once"),
    ("frequencies", "frequencies differ"),
    ("weights", "weights hash"),
    ("rehashed_weights", "Replay differs"),
])
def test_replay_rejects_tampered_run(run_dir, damage, message):
    name = "weights.pt" if "weights" in damage else "results.pt"
    saved = torch.load(run_dir / name, weights_only=True)
    if damage == "score":
        saved["folds"][0]["learned_correlation"] += 1e-6
    elif damage == "duplicate_folds":
        saved["folds"] = [saved["folds"][0]] * 3
    elif damage == "frequencies":
        saved["frequencies_hz"] += 1
    else:
        next(value for key, value in saved["folds"][1]["state_dict"].items() if key.endswith("bias"))[0] += 0.1
    torch.save(saved, run_dir / name)
    if damage == "rehashed_weights":
        config = load_config(run_dir)
        config["weights_sha256"] = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        (run_dir / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        load_run(run_dir)


def test_replay_rejects_wrong_cache(run_dir):
    config = load_config(run_dir)
    cache = load_cache(config["cache_path"])
    with pytest.raises(ValueError, match="preprocessing_id differs"):
        load_run(run_dir, {**cache, "preprocessing_id": "other"})
    changed = {**cache, "subjects": [dict(subject) for subject in cache["subjects"]]}
    changed["subjects"][0]["empirical_meg"] = changed["subjects"][0]["empirical_meg"].flip(-1)
    with pytest.raises(ValueError, match="Replay differs"):
        load_run(run_dir, changed)
    with open(config["cache_path"], "ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="cache hash"):
        load_run(run_dir)


def test_failed_run_retains_error_and_log(run_entry, tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("stopped in training")

    monkeypatch.setattr(run, "run_loocv", fail)
    with pytest.raises(RuntimeError):
        run.run_one(run_entry, tmp_path)
    directory = tmp_path / run_entry["id"]
    config = load_config(directory)
    assert config["status"] == "failed"
    assert "stopped in training" in config["error"]
    assert "Traceback" in (directory / "training.log").read_text()


def test_nested_run_saves_selected_models_and_reports(run_entry, tmp_path):
    candidate = {
        "candidate_id": "test/verification", "model_config": run_entry["model_config"],
        "training_config": {"epochs": 1, "learning_rate": 0.001},
    }
    directory = run.run_one({
        **{key: run_entry[key] for key in ("cache_path", "cache_sha256")},
        "id": "test/nested", "evaluation": "nested_cross_validation",
        "protocol": {
            "outer_strategy": "leave_one_subject_out", "inner_folds": 2,
            "split_seed": 1701, "training_seed": 7, "candidates": [candidate],
            "declared_comparisons": ["selected_mlp_vs_analytical"],
        },
    }, tmp_path)
    results = torch.load(directory / "results.pt", weights_only=True)
    assert results["status"] == "complete"
    assert len(results["outer_folds"]) == 3
    assert set(torch.load(directory / "weights.pt", weights_only=True)["folds"]) == {1, 2, 3}
    report_run(directory)
    _assert_figures(directory)
    assert len(_rows(directory / "tables/inner_subject_scores.csv")) == 6
    assert len(_rows(directory / "tables/inner_training_history.csv")) == 6
    assert len(_rows(directory / "tables/training_history.csv")) == 3
