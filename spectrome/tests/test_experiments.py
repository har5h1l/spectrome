"""Catalog alignment and safe launch behavior."""

import os

import pytest

from spectrome.learning import run
from spectrome.learning.analysis.loading import load_run_config
from spectrome.learning.paths import CONFIGS, COHORT_CACHE, RESULTS
from spectrome.learning.training.experiments import load_experiment, verify_completed
from spectrome.tests.test_training_analysis import records, run_entry, small_cache  # noqa: F401


def test_completed_run_records_match_the_catalog():
    entries = {
        entry["id"]: entry for config in CONFIGS.glob("*.toml")
        for entry in load_experiment(config.stem, verify_cache=False) if entry["completed"]
    }
    saved = {str(path.parent.relative_to(RESULTS)): load_run_config(path.parent)
             for path in RESULTS.rglob("config.json")
             if load_run_config(path.parent)["status"] == "complete"}
    assert not entries.keys() - saved.keys()
    for name, record in saved.items():
        experiment, relative = name.split("/", 1)
        entry, = [item for item in load_experiment(experiment, only=relative, verify_cache=False)
                  if item["id"] == name]
        for key in ("id", "evaluation", "cache_path", "cache_sha256"):
            assert record[key] == entry[key]
        if "protocol" in entry:
            assert record["protocol"] == entry["protocol"]
        else:
            assert record["model_config"] == entry["model_config"]
            assert {key: record["training_config"][key] for key in entry["training_config"]} == entry["training_config"]


def test_nested_candidates_and_path_validation():
    entries = load_experiment("graph_mlp", verify_cache=False)
    nested, = [entry for entry in entries if entry["evaluation"] == "nested_cross_validation"]
    assert nested["protocol"]["outer_folds"] == nested["protocol"]["inner_folds"] == 5
    ids = {entry["id"] for entry in entries}
    assert all(candidate["candidate_id"] in ids for candidate in nested["protocol"]["candidates"])
    entries = load_experiment("graph_mlp", only="tau_e/", verify_cache=False)
    assert len(entries) == 8
    assert all(entry["id"].startswith("graph_mlp/tau_e/") for entry in entries)
    with pytest.raises(ValueError, match="single path"):
        load_experiment("../graph_mlp")
    with pytest.raises(ValueError, match="No matching"):
        load_experiment("graph_mlp", only="missing", verify_cache=False)


def test_queue_checks_existing_folders_before_launching(run_entry, tmp_path, monkeypatch):
    directory = run.run_experiment(tmp_path / run_entry["id"], run_entry)
    attempted = []
    monkeypatch.setattr(run, "run_experiment", lambda path, entry: attempted.append(entry["id"]))
    later = {**run_entry, "id": "test/later"}
    last = {**run_entry, "id": "test/last"}
    assert run.run_experiments([run_entry, later, last], root=tmp_path)[0] == directory
    assert attempted == [later["id"], last["id"]]
    attempted.clear()
    with pytest.raises(ValueError, match="settings differ"):
        run.run_experiments([later, {**run_entry, "training_config": {
            **run_entry["training_config"], "seed": 10,
        }}], root=tmp_path)
    assert attempted == []
    with pytest.raises(ValueError, match="Incomplete"):
        run.run_experiments([later, {**last, "completed": True}], root=tmp_path)
    assert attempted == []


def test_completed_run_refuses_weights_with_wrong_hash(run_entry, tmp_path):
    directory = run.run_experiment(tmp_path / run_entry["id"], run_entry)
    with (directory / "weights.pt").open("ab") as stream:
        stream.write(b"damage")
    with pytest.raises(ValueError, match="weights hash"):
        verify_completed(run_entry, tmp_path)


@pytest.mark.slow
def test_catalog_rejects_cache_with_wrong_hash(tmp_path):
    if not COHORT_CACHE.exists():
        pytest.skip("Canonical cache must be present locally")
    cache_path = tmp_path / COHORT_CACHE.relative_to(RESULTS.parent)
    cache_path.parent.mkdir(parents=True)
    cache_path.write_bytes(os.urandom(16))
    with pytest.raises(ValueError, match="cache hash"):
        load_experiment("graph_mlp", repo=tmp_path)


def test_joint_and_graph_pe_catalog_order_and_budget():
    joint = load_experiment("joint_filters", verify_cache=False)
    graph = load_experiment("graph_mlp", only="positional_encoding/", verify_cache=False)
    assert len(joint) == 18 and len(graph) == 6
    assert [entry["id"].rsplit("/", 1)[-1] for entry in joint[:6]] == [
        "medium_noPE", "medium_noPE", "medium_K8", "medium_K8", "medium_K4", "medium_K4",
    ]
    assert [entry["id"].rsplit("/", 1)[-1] for entry in graph] == [
        "small_K8", "small_K4", "medium_K8", "medium_K4", "large_K8", "large_K4",
    ]
    for entry in joint + graph:
        assert not entry["completed"]
        assert entry["training_config"] == {"epochs": 5000, "learning_rate": 0.0003, "seed": 7}
        filters = entry["model_config"]["filters"]
        harmonics = filters["graph"]["harmonics"]
        assert entry["id"].endswith(f"K{harmonics}" if harmonics else "noPE")
        expected_local = ("shared" if "shared_mlp/" in entry["id"]
                          else "mlp" if "separate_mlps/" in entry["id"] else "analytical")
        assert filters["local"]["type"] == expected_local
        if expected_local == "mlp":
            assert filters["graph"] == filters["local"]
