"""Catalog alignment and safe launch behavior."""

import os

import pytest

from spectrome.learning import run
from spectrome.learning.analysis.loading import load_run_config
from spectrome.learning.paths import CONFIGS, COHORT_CACHE, RESULTS
from spectrome.learning.training.experiments import load_experiment, validate_launch, verify_completed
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
    joint = [entry for entry in load_experiment("joint_filters", verify_cache=False)
             if "/correction/" not in entry["id"]]
    graph = load_experiment("graph_mlp", only="positional_encoding/", verify_cache=False)
    assert len(joint) == 18 and len(graph) == 6
    assert [entry["id"].rsplit("/", 1)[-1] for entry in joint[:6]] == [
        "medium_noPE", "medium_noPE", "medium_K8", "medium_K8", "medium_K4", "medium_K4",
    ]
    assert [entry["id"].rsplit("/", 1)[-1] for entry in graph] == [
        "small_K8", "small_K4", "medium_K8", "medium_K4", "large_K8", "large_K4",
    ]
    for entry in joint + graph:
        assert entry["training_config"] == {"epochs": 5000, "learning_rate": 0.0003, "seed": 7}
        filters = entry["model_config"]["filters"]
        harmonics = filters["graph"]["harmonics"]
        assert entry["id"].endswith(f"K{harmonics}" if harmonics else "noPE")
        expected_local = ("shared" if "shared_mlp/" in entry["id"]
                          else "mlp" if "separate_mlps/" in entry["id"] else "analytical")
        assert filters["local"]["type"] == expected_local
        if expected_local == "mlp":
            assert filters["graph"] == filters["local"]


def test_isolation_and_joint_correction_catalog():
    isolation = load_experiment("isolation", verify_cache=False)
    joint = load_experiment("joint_filters", only="correction/", verify_cache=False)
    names = ["mlp_correction_medium_noPE", "mlp_correction_medium_K4", "mlp_correction_medium_K8",
             "per_bin_correction_lr1e-3", "per_bin_correction_lr1e-2"]
    free = ["per_bin_free_lr1e-3", "per_bin_free_lr1e-2", "mlp_free_medium_K4"]
    assert [entry["id"] for entry in isolation] == (
        [f"isolation/local/{name}" for name in names + free]
        + [f"isolation/graph/{name}" for name in names])
    rates = {"lr1e-3": 0.001, "lr1e-2": 0.01}
    for entry in isolation:
        _, slot, name = entry["id"].split("/")
        filters = entry["model_config"]["filters"]
        assert filters["graph" if slot == "local" else "local"] == {"type": "analytical"}
        learned = filters[slot]
        assert learned["type"] == ("mlp" if name.startswith("mlp") else "per_bin")
        assert learned.get("form", "free") == ("correction" if "correction" in name else "free")
        assert entry["training_config"] == {
            "epochs": 5000, "learning_rate": rates.get(name.rsplit("_", 1)[-1], 0.0003), "seed": 7}
        if learned["type"] == "mlp":
            assert learned["hidden_sizes"] == [128, 128, 128]
            assert name.endswith(f"K{learned['harmonics']}" if learned["harmonics"] else "noPE")
    assert [entry["id"].rsplit("_", 1)[-1] for entry in joint] == ["noPE", "K4", "K8"]
    for entry in joint:
        filters = entry["model_config"]["filters"]
        assert filters["graph"] == filters["local"] and filters["graph"]["form"] == "correction"


HEADER = f"""
title = "Test"
question = "Test"
cache = "{COHORT_CACHE.relative_to(RESULTS.parent).as_posix()}"
cache_sha256 = "{'0' * 64}"
[sizes]
small = [4]
[defaults]
epochs = 2
learning_rate = 0.1
seed = 7
"""


def _load(tmp_path, runs, header=HEADER):
    (tmp_path / "test.toml").write_text(header + runs)
    return load_experiment("test", configs=tmp_path, results=tmp_path, verify_cache=False)


@pytest.mark.parametrize("settings, message", [
    ('graph = "per_bin"\nharmonics = 4', "does not use.*harmonics"),
    ('graph = "per_bin"\ntau_e = true', "does not use.*tau_e"),
    ('graph = "per_bin"\nsize = "small"', "does not use.*size"),
    ('size = "small"\nlearn = ["tau"]', "does not use.*learn"),
    ('graph = "per_bin"\nform = "correction"\ninit = { tau = 0.01 }', "does not use.*init"),
    ('graph = "gamma"\nform = "correction"\nlearn = ["tau"]\ninit = {}', "does not use.*form"),
    ('size = "small"\ninner_folds = 5', "does not use.*inner_folds"),
    ('size = "small"\nepoch = 9', "does not use.*epoch"),
    ('size = "huge"', "Unknown size"),
    ('graph = "spline"', "Unknown filter"),
    ('graph = "analytical"', "at least one target"),
    ('size = "small"\nactivation = "relu"', "activation must be"),
])
def test_loader_rejects_settings_a_run_does_not_use(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, f'[[runs]]\nid = "a"\n{settings}\n')


def test_loader_checks_defaults_and_allows_shared_ones(tmp_path):
    run_text = '[[runs]]\nid = "a"\nsize = "small"\n'
    with pytest.raises(ValueError, match="unknown .defaults. settings.*epoch"):
        _load(tmp_path, "epoch = 9\n" + run_text)
    with pytest.raises(ValueError, match="unknown catalog settings.*default"):
        _load(tmp_path, "[default]\nseed = 8\n" + run_text)
    entry, = _load(tmp_path, "init = { tau = 0.01 }\n" + run_text)
    assert "init" not in entry["model_config"]["filters"]["graph"]


def test_invalid_filters_leave_no_run_folder(run_entry, tmp_path):
    entry = {**run_entry, "model_config": {"filters": {
        "graph": {"type": "analytical"}, "local": {"type": "analytical"}}}}
    with pytest.raises(ValueError, match="at least one target"):
        validate_launch(entry)
    with pytest.raises(ValueError, match="at least one target"):
        run.run_experiment(tmp_path / "invalid", entry)
    assert not (tmp_path / "invalid").exists()
