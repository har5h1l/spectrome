"""Canonical run storage, exports, and replay on bounded test fixtures."""

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectrome.learning.analysis import analyze_run, export_results, plot_results
from spectrome.learning.run import run_experiment
from spectrome.learning.training.loocv import run_loocv
from spectrome.learning.training.records import file_sha256
from spectrome.tests.test_cohort_training import fit_settings, records, small_cache  # noqa: F401


@pytest.fixture
def saved_result(small_cache, tmp_path):
    return run_loocv(small_cache, tmp_path, **fit_settings())


@pytest.fixture
def run_entry(small_cache, tmp_path):
    source = tmp_path / "cohort.pt"
    torch.save(small_cache, source)
    return {
        **fit_settings(), "id": "test/verification", "completed": False,
        "evaluation": "leave_one_subject_out",
        "cache_path": str(source), "cache_sha256": file_sha256(source),
    }


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_csv_metrics_match_saved_held_out_results(small_cache, saved_result, tmp_path):
    tables = export_results(saved_result, small_cache, tmp_path / "tables")
    subjects = _rows(tables["subject_scores"])
    regions = _rows(tables["region_scores"])
    history = _rows(tables["training_history"])
    filters = _rows(tables["filter_values"])
    assert len(subjects) == 3 and len(regions) == 3 * 68
    assert len(history) == 3 * 2 and len(filters) == 3 * 5
    assert len(_rows(tables["dense_filter_values"])) == 3 * 431
    for row, fold in zip(subjects, saved_result["folds"]):
        assert row["subject_id"] == fold["held_out_subject_id"]
        for key in ("learned_training_correlation", "analytical_training_correlation",
                    "learned_correlation", "analytical_correlation"):
            assert float(row[key]) == pytest.approx(fold[key])
        regional = [float(r["learned_correlation"]) for r in regions if r["subject_id"] == row["subject_id"]]
        assert np.mean(regional) == pytest.approx(float(row["learned_correlation"]))
    value = saved_result["folds"][0]["Fe_graph"][0]
    assert float(filters[0]["learned_real"]) == pytest.approx(value.real.item())
    assert float(filters[0]["learned_imaginary"]) == pytest.approx(value.imag.item())
    assert float(filters[0]["learned_magnitude"]) == pytest.approx(value.abs().item())


def test_analysis_rejects_wrong_cache_and_duplicate_folds(small_cache, saved_result, tmp_path):
    with pytest.raises(ValueError, match="frequencies"):
        export_results(saved_result, {**small_cache, "frequencies_hz": small_cache["frequencies_hz"] + 1},
                       tmp_path / "wrong")
    duplicated = {**saved_result, "folds": [saved_result["folds"][0]] * 3}
    with pytest.raises(ValueError, match="exactly one"):
        export_results(duplicated, small_cache, tmp_path / "duplicate")
    changed = {**small_cache, "subjects": [dict(s) for s in small_cache["subjects"]]}
    changed["subjects"][0]["empirical_meg"] = changed["subjects"][0]["empirical_meg"].flip(-1)
    with pytest.raises(ValueError, match="Recomputed scores"):
        export_results(saved_result, changed, tmp_path / "changed")


def test_figures_cover_all_subjects_and_close_handles(small_cache, saved_result, tmp_path):
    import matplotlib.pyplot as plt
    paths = plot_results(saved_result, small_cache, tmp_path / "figures", per_subject=True)
    assert len(paths) == 4 + 2 * 3
    assert all(path.suffix == ".png" for path in paths)
    assert len(list((tmp_path / "figures/subjects").glob("*/spectra.png"))) == 3
    assert len(list((tmp_path / "figures/subjects").glob("*/filter.png"))) == 3
    assert all(path.is_file() and path.stat().st_size > 100 for path in paths)
    assert not plt.get_fignums()


def test_run_references_cache_and_verifies_artifacts(run_entry, tmp_path):
    directory = run_experiment(tmp_path / "verification", run_entry)
    config = json.loads((directory / "config.json").read_text())
    assert config["status"] == "complete" and config["n_subjects"] == 3
    assert config["cache_path"] == run_entry["cache_path"]
    assert {p.name for p in directory.glob("*.pt")} == {"results.pt", "weights.pt"}
    assert len(_rows(directory / "tables/subject_scores.csv")) == 3
    assert "fold=3/3" in (directory / "training.log").read_text()
    with pytest.raises(FileExistsError):
        run_experiment(directory, run_entry)
    regenerated = analyze_run(directory)
    assert len(regenerated["tables"]) == 5
    assert len(regenerated["figures"]) == 4
    assert "Subjects improved" in regenerated["summary"].read_text()
    with open(config["cache_path"], "ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="cache hash"):
        analyze_run(directory)


def test_failed_run_retains_error_and_log(run_entry, tmp_path):
    directory = tmp_path / "failed"
    with pytest.raises(FileNotFoundError):
        run_experiment(directory, {**run_entry, "cache_path": str(tmp_path / "missing.pt")})
    config = json.loads((directory / "config.json").read_text())
    assert config["status"] == "failed"
    assert "FileNotFoundError" in config["error"]
    assert "Traceback" in (directory / "training.log").read_text()


def test_nested_writer_saves_selected_models_and_replay(run_entry, tmp_path):
    candidate = {
        "candidate_id": "test/verification", "model_config": run_entry["model_config"],
        "training_config": {"epochs": 1, "learning_rate": 0.001},
    }
    directory = run_experiment(tmp_path / "nested", {
        **{key: run_entry[key] for key in ("cache_path", "cache_sha256", "completed")},
        "id": "test/nested", "evaluation": "nested_cross_validation",
        "protocol": {
            "outer_strategy": "leave_one_subject_out", "inner_folds": 2,
            "split_seed": 1701, "training_seed": 7, "candidates": [candidate],
            "declared_comparisons": ["selected_mlp_vs_analytical"],
        },
    })
    results = torch.load(directory / "results.pt", weights_only=True)
    assert results["status"] == "complete"
    assert len(results["outer_folds"]) == 3
    assert len(_rows(directory / "tables/inner_subject_scores.csv")) == 6
    assert len(_rows(directory / "tables/inner_training_history.csv")) == 6
    assert len(_rows(directory / "tables/training_history.csv")) == 3
    assert set(torch.load(directory / "weights.pt", weights_only=True)["folds"]) == {1, 2, 3}
