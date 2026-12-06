"""Queue checks use fake runners and never launch queued cohort experiments."""

import json

import pytest

pytest.importorskip("torch")
from spectrome.learning.training import run


PARAMETERS = dict(hidden_sizes=[8], activation="tanh", omega_scale=282.7433388230814,
                  epochs=100, learning_rate=0.001, seed=7)


def queue(tmp_path, *names):
    path = tmp_path / "queue.json"
    path.write_text(json.dumps([{"results_dir": name, "parameters": PARAMETERS} for name in names]))
    return path


def completed(directory, *, seed=7):
    directory.mkdir(parents=True)
    record = {"status": "complete", "results_path": "results.pt",
              "model_config": {key: PARAMETERS[key] for key in ("hidden_sizes", "omega_scale")},
              "training_config": {"epochs": 100, "learning_rate": 0.001, "seed": seed}}
    (directory / "config.json").write_text(json.dumps(record))
    (directory / "results.pt").write_bytes(b"fake result for queue bookkeeping")


@pytest.fixture
def mock_result_verification(monkeypatch):
    """Queue-routing tests use fake files; integrity tests use real checkpoints."""
    monkeypatch.setattr("spectrome.learning.analysis.loading.load_loocv_run", lambda *args: None)


def test_skips_complete_and_runs_missing_in_order(tmp_path, monkeypatch, mock_result_verification):
    root = tmp_path / "results"
    completed(root / "existing")  # Older records omit activation; default is Tanh.
    calls = []

    def execute(directory, **parameters):
        calls.append((directory.name, parameters))
        completed(directory)

    monkeypatch.setattr(run, "run_experiment", execute)
    path = queue(tmp_path, "existing", "next", "last")
    directories = run.run_experiments(path, results_root=root)
    assert [p.name for p in directories] == ["existing", "next", "last"]
    assert calls == [("next", PARAMETERS), ("last", PARAMETERS)]
    run.run_experiments(path, results_root=root)
    assert len(calls) == 2


@pytest.mark.parametrize("status", [None, "failed", "training", "complete"])
def test_incomplete_directory_stops_without_training(tmp_path, monkeypatch, status):
    root = tmp_path / "results"
    directory = root / "existing"
    directory.mkdir(parents=True)
    if status is not None:
        (directory / "config.json").write_text(json.dumps({"status": status}))
    monkeypatch.setattr(run, "run_experiment", lambda *a, **k: pytest.fail("Do not resume or overwrite"))
    with pytest.raises(RuntimeError, match="incomplete"):
        run.run_experiments(queue(tmp_path, "existing", "later"), results_root=root)


def test_mismatched_completed_settings_stop(tmp_path, monkeypatch):
    root = tmp_path / "results"
    completed(root / "existing", seed=11)
    monkeypatch.setattr(run, "run_experiment", lambda *a, **k: pytest.fail("Do not overwrite"))
    with pytest.raises(ValueError, match="settings differ"):
        run.run_experiments(queue(tmp_path, "existing"), results_root=root)


@pytest.mark.parametrize("saved_conditioned", [False, True])
def test_completed_runs_cannot_substitute_the_other_condition(tmp_path, monkeypatch, saved_conditioned):
    root = tmp_path / "results"
    directory = root / "existing"
    completed(directory)
    config_path = directory / "config.json"
    path = queue(tmp_path, "existing")
    if saved_conditioned:
        config = json.loads(config_path.read_text())
        config["model_config"]["tau_e_conditioned"] = True
        config_path.write_text(json.dumps(config))
    else:
        entries = json.loads(path.read_text())
        entries[0]["parameters"]["tau_e_conditioned"] = True
        path.write_text(json.dumps(entries))
    monkeypatch.setattr(run, "run_experiment", lambda *a, **k: pytest.fail("Do not overwrite"))
    with pytest.raises(ValueError, match="settings differ"):
        run.run_experiments(path, results_root=root)


def test_training_failure_stops_before_later_experiments(tmp_path, monkeypatch):
    calls = []

    def fail(directory, **parameters):
        calls.append(directory.name)
        raise RuntimeError("training failed")

    monkeypatch.setattr(run, "run_experiment", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        run.run_experiments(queue(tmp_path, "first", "later"), results_root=tmp_path / "results")
    assert calls == ["first"]


def test_output_directory_must_stay_inside_results(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        run.run_experiments(queue(tmp_path, "../outside"), results_root=tmp_path / "results")
