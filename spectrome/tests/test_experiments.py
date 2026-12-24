"""Experiment catalogs, saved-run alignment and safe launch behavior."""

import pytest

from spectrome.learning import run
from spectrome.learning.experiments import CONFIGS, is_complete, load_comparisons, load_experiment, validate_run
from spectrome.learning.records import RESULTS


def test_completed_run_records_match_the_catalog():
    entries = {entry["id"]: entry for config in CONFIGS.glob("*.toml")
               for entry in load_experiment(config.stem)}
    saved = [path.parent for path in RESULTS.rglob("config.json")]
    assert len(saved) >= 77
    for run_dir in saved:
        assert is_complete(entries[run_dir.relative_to(RESULTS).as_posix()], run_dir)


def test_nested_candidates_and_run_selection():
    entries = load_experiment("graph_mlp")
    nested, = [entry for entry in entries if entry["evaluation"] == "nested_cross_validation"]
    assert nested["protocol"]["outer_folds"] == nested["protocol"]["inner_folds"] == 5
    ids = {entry["id"] for entry in entries}
    assert all(candidate["candidate_id"] in ids for candidate in nested["protocol"]["candidates"])
    entries = load_experiment("graph_mlp", only="tau_e/")
    assert len(entries) == 8
    assert all(entry["id"].startswith("graph_mlp/tau_e/") for entry in entries)
    with pytest.raises(ValueError, match="No matching"):
        load_experiment("graph_mlp", only="missing")


def test_run_experiment_checks_existing_folders_before_training(run_entry, tmp_path, monkeypatch):
    run.run_one(run_entry, tmp_path)
    later = {**run_entry, "id": "test/later"}
    last = {**run_entry, "id": "test/last"}
    entries, trained, reported = [run_entry, later, last], [], []
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "load_experiment", lambda name, only: entries)
    monkeypatch.setattr(run, "run_one", lambda entry: trained.append(entry["id"]))
    monkeypatch.setattr(run, "report_experiment", lambda name, run_ids: reported.extend(run_ids))
    run.run_experiment("test")
    assert trained == [later["id"], last["id"]]
    assert reported == [run_entry["id"], later["id"], last["id"]]

    trained.clear()
    with pytest.raises(SystemExit, match="test/later, test/last"):
        run.run_experiment("test", report_only=True)
    entries[:] = [later, {**run_entry, "training_config": {**run_entry["training_config"], "seed": 10}}]
    with pytest.raises(ValueError, match="training_config differs"):
        run.run_experiment("test")
    (tmp_path / last["id"]).mkdir()
    entries[:] = [later, last]
    with pytest.raises(ValueError, match="Incomplete"):
        run.run_experiment("test")
    assert not trained


def test_joint_and_graph_pe_catalog_order_and_budget():
    joint = [entry for entry in load_experiment("joint_filters")
             if "/correction/" not in entry["id"]]
    graph = load_experiment("graph_mlp", only="positional_encoding/")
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
    isolation = load_experiment("isolation")
    joint = load_experiment("joint_filters", only="correction/")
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
cache = "results/caches/cohort.pt"
cache_sha256 = "{'0' * 64}"
[sizes]
small = [4]
[defaults]
epochs = 2
learning_rate = 0.1
seed = 7
"""


def _write(tmp_path, runs, header=HEADER):
    (tmp_path / "test.toml").write_text(header + runs)


def _load(tmp_path, runs, header=HEADER):
    _write(tmp_path, runs, header)
    return load_experiment("test", configs=tmp_path)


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


@pytest.mark.parametrize("name", ["analytical_baselines", "graph_mlp", "isolation", "joint_filters"])
def test_declared_comparisons_load(name):
    assert load_comparisons(name)


def _comparison(runs='["test/a", "test/b"]', extra=""):
    return (f'[[comparisons]]\nid = "c"\nquestion = "Q"\nlabels = ["A", "B"]\n'
            f'rows = [{{ name = "row", runs = {runs} }}]\n{extra}')


@pytest.mark.parametrize("comparisons, message", [
    (_comparison('["test/a", "test/missing"]'), "undeclared runs.*test/missing"),
    (_comparison('["test/a"]'), "one run per label"),
    (_comparison() + _comparison(), "IDs must be unique"),
    (_comparison(extra="note = 1\n"), "note"),
])
def test_loader_rejects_bad_comparisons(tmp_path, comparisons, message):
    runs = "".join(f'[[runs]]\nid = "{name}"\nsize = "small"\n' for name in "ab")
    _write(tmp_path, runs + comparisons)
    with pytest.raises(ValueError, match=message):
        load_comparisons("test", configs=tmp_path)


@pytest.mark.parametrize("change, error, message", [
    ({"model_config": {"filters": {"graph": {"type": "analytical"}}}}, ValueError, "at least one target"),
    ({"cache_path": "missing.pt"}, FileNotFoundError, "missing.pt"),
    ({"cache_sha256": "0" * 64}, ValueError, "cache hash"),
])
def test_bad_launch_leaves_no_run_folder(run_entry, tmp_path, change, error, message):
    entry = {**run_entry, **change}
    if "model_config" in change:
        with pytest.raises(error, match=message):
            validate_run(entry)
    with pytest.raises(error, match=message):
        run.run_one(entry, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
