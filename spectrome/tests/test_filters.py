"""Filter package: gamma and per-bin filters, the factory, layouts and training."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectrome.filters import (
    FeGraphMLP,
    FilterSet,
    GammaFilter,
    PerBinFilter,
    build_filters,
    gamma_kernel,
    normalize_config,
)
from spectrome.filters import gamma as gamma_module
from spectrome.learning.data.data import prepare_spectral_subject
from spectrome.learning.paths import resolve_cache_path
from spectrome.learning.data.helpers import forward_source_sha256, validate_training_cache
from spectrome.learning.analysis import analyze_run
from spectrome.learning.training.queue import parse_run_arguments
from spectrome.learning.training.run import run_experiment, run_experiments
from spectrome.learning.spectra import evaluate_filter, predict_spectra, subject_correlation
from spectrome.learning.training.training import train_filter

FIXTURE = Path(__file__).with_name("fixtures") / "mlp_reference_cache.pt"
RUN13 = Path(__file__).resolve().parents[2] / "results/mlp/sweep/h128x5_tanh_e5000_lr3e-4"
LEGACY = {"hidden_sizes": [4], "omega_scale": 100.0, "activation": "tanh"}
TRAINING = {"epochs": 3, "learning_rate": 1e-2, "seed": 7}


@pytest.fixture(scope="module")
def reference():
    cache = torch.load(FIXTURE, map_location="cpu", weights_only=True)
    return cache["omega"], [prepare_spectral_subject(row) for row in cache["subjects"]]


def _gamma_config(learn=("tau",)):
    return {"filters": {
        "graph": {"type": "gamma", "learn": list(learn),
                  "init": {"tau": 0.01, "gain": 1.0, "shape": 2.0}},
        "local": {"type": "analytical"},
    }}


# Test 5: the gamma filter reproduces R1 when started at the subject's tau_e.

def test_gamma_filter_at_tau_e_reproduces_r1(reference):
    omega, subjects = reference
    for subject in subjects:
        tau_e = subject["parameters"]["tau_e"].item()
        gamma = GammaFilter(init={"tau": tau_e, "gain": 1.0, "shape": 2.0}, learn=("tau",))
        kernel = gamma(omega)
        assert kernel.dtype == torch.complex128 and kernel.shape == omega.shape
        torch.testing.assert_close(kernel, gamma_kernel(omega, 2, tau_e), rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(predict_spectra(subject, {"graph": kernel}),
                                   predict_spectra(subject), rtol=1e-9, atol=1e-12)


def test_gamma_filter_learns_only_the_listed_values():
    gamma = GammaFilter(init={"tau": 0.01}, learn=("tau", "shape"))
    assert sorted(name for name, _ in gamma.named_parameters()) == ["log_shape", "log_tau"]
    fixed = dict(gamma.named_buffers())
    assert set(fixed) == {"log_gain"} and fixed["log_gain"].item() == 0.0
    torch.testing.assert_close(
        torch.exp(gamma.log_tau), torch.tensor(0.01, dtype=torch.float64))


@pytest.mark.parametrize("kwargs, message", [
    ({"init": {"tau": 0.0}}, "positive"),
    ({"init": {"shape": float("nan")}}, "positive"),
    ({"init": {"speed": 1.0}}, "unknown"),
    ({"learn": ("tau", "tau")}, "duplicate"),
    ({"learn": ("offset",)}, "unknown"),
    ({"learn": ()}, "at least one"),
])
def test_gamma_filter_rejects_bad_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GammaFilter(**kwargs)


# Test 7: the per-bin filter is tied to one frequency grid.

def test_per_bin_filter_refuses_another_grid(reference):
    omega, _ = reference
    values = gamma_kernel(omega, 2, 0.01)
    per_bin = PerBinFilter(omega, values)
    torch.testing.assert_close(per_bin(omega), values, rtol=0, atol=0)
    with pytest.raises(ValueError, match="grid"):
        per_bin(omega * 1.01)
    with pytest.raises(ValueError, match="grid"):
        per_bin(omega[:-1])
    with pytest.raises(ValueError, match="one complex value per frequency"):
        PerBinFilter(omega, values[:-1])


# Test 8: gradients reach every learned value, including a local-target MLP.

def test_gradients_reach_every_gamma_value(reference):
    omega, subjects = reference
    gamma = GammaFilter(init={"tau": 0.01}, learn=("tau", "gain", "shape"))
    subject_correlation(subjects[0], {"graph": gamma(omega)}).backward()
    for name in ("log_tau", "log_gain", "log_shape"):
        grad = getattr(gamma, name).grad
        assert grad is not None and torch.isfinite(grad) and grad != 0, name


def test_gradients_reach_every_per_bin_value(reference):
    omega, subjects = reference
    per_bin = PerBinFilter(omega, gamma_kernel(omega, 2, 0.01))
    subject_correlation(subjects[0], {"graph": per_bin(omega)}).backward()
    for name in ("real", "imag"):
        grad = getattr(per_bin, name).grad
        assert torch.isfinite(grad).all() and (grad != 0).all(), name


def test_gradients_reach_a_local_target_mlp(reference):
    omega, subjects = reference
    torch.manual_seed(7)
    filters = build_filters({"filters": {"graph": {"type": "analytical"},
                                         "local": {"type": "mlp", **LEGACY}}})
    values = filters(omega)
    assert values["graph"] is None and values["local"].shape == omega.shape
    subject_correlation(subjects[0], values).backward()
    grads = [p.grad for p in filters.parameters()]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any((g != 0).any() for g in grads)


# Forward-model targets through predict_spectra.

def test_spectra_accept_graph_tensor_or_target_mapping(reference):
    omega, subjects = reference
    subject = subjects[0]
    kernel = gamma_kernel(omega, 2.5, 0.012)
    bare = predict_spectra(subject, kernel)
    torch.testing.assert_close(predict_spectra(subject, {"graph": kernel}), bare,
                               rtol=0, atol=0)
    torch.testing.assert_close(predict_spectra(subject, {"graph": kernel, "local": None}), bare,
                               rtol=0, atol=0)
    assert not torch.allclose(predict_spectra(subject, {"local": kernel}), predict_spectra(subject))
    with pytest.raises(ValueError, match="graph.*local"):
        predict_spectra(subject, {"graf": kernel})
    with pytest.raises(ValueError, match="shape"):
        predict_spectra(subject, {"local": kernel[:-1]})


def test_raw_cached_subject_accepts_local_filter(reference):
    omega, subjects = reference
    raw = {key: value for key, value in subjects[0].items()
           if key not in ("spectral_response", "transformed_target", "target_norm")}
    kernel = gamma_kernel(omega, 2.5, 0.012)
    torch.testing.assert_close(predict_spectra(raw, {"local": kernel}),
                               predict_spectra(subjects[0], {"local": kernel}),
                               rtol=1e-10, atol=1e-12)


# Factory and configuration.

def test_legacy_flat_config_is_a_graph_mlp_with_analytical_local():
    assert normalize_config(LEGACY) == {
        "graph": {"type": "mlp", **LEGACY, "tau_e_conditioned": False},
        "local": {"type": "analytical"},
    }
    filters = build_filters(LEGACY)
    assert isinstance(filters, FilterSet) and filters.layout == "legacy"
    assert list(filters.filters) == ["graph"]
    assert isinstance(filters.filters["graph"], FeGraphMLP)
    assert not filters.needs_context


def test_conditioned_mlp_needs_the_subject_tau_e(reference):
    omega, subjects = reference
    filters = build_filters({**LEGACY, "tau_e_conditioned": True})
    assert filters.needs_context and filters.context_keys == ("tau_e",)
    values = filters(omega, subjects[0]["parameters"])
    assert values["graph"].shape == omega.shape
    with pytest.raises(ValueError, match="tau_e"):
        filters(omega, {})


def test_per_bin_is_built_on_the_training_grid(reference):
    omega, _ = reference
    config = {"filters": {"graph": {"type": "per_bin",
                                    "init": {"tau": 0.01, "gain": 1.0, "shape": 2.0}},
                          "local": {"type": "analytical"}}}
    filters = build_filters(config, omega)
    torch.testing.assert_close(filters(omega)["graph"], gamma_kernel(omega, 2, 0.01),
                               rtol=0, atol=0)
    with pytest.raises(ValueError, match="frequency grid"):
        build_filters(config)


@pytest.mark.parametrize("config, message", [
    ({"filters": {"graph": {"type": "analytical"}, "local": {"type": "analytical"}}},
     "learned filter"),
    ({"filters": {"graph": {"type": "transformer"}}}, "unknown filter type"),
    ({"filters": {"surface": {"type": "analytical"}}}, "unknown target"),
    ({"filters": {"graph": {"learn": ["tau"]}}}, "type"),
    ({"filters": {"graph": {"type": "gamma", "tau": 0.01}}}, "unknown"),
    ({"filters": {"graph": {"type": "gamma", "init": {"tau": 0.01}}}}, "learn explicitly"),
    ({"filters": {}, "hidden_sizes": [4]}, "either"),
    ({"hidden_sizes": [4]}, "hidden_sizes"),
])
def test_factory_rejects_bad_configs(config, message):
    with pytest.raises(ValueError, match=message):
        build_filters(config)


# Checkpoint layouts. The layout follows the config form, so legacy runs keep
# writing the old `network.*` keys and either layout loads.

def test_checkpoint_layouts_round_trip(reference):
    omega, _ = reference
    torch.manual_seed(7)
    legacy = build_filters(LEGACY)
    plain = FeGraphMLP(**{**LEGACY, "tau_e_conditioned": False})
    plain.load_state_dict(legacy.checkpoint_state_dict())  # old keys, as saved today
    assert set(legacy.checkpoint_state_dict()) == set(plain.state_dict())
    assert all(key.startswith("filters.graph.") for key in legacy.state_dict())

    for source in (legacy.checkpoint_state_dict(), legacy.state_dict()):
        torch.manual_seed(11)
        other = build_filters(LEGACY)
        other.load_checkpoint_state_dict(source)
        torch.testing.assert_close(other(omega)["graph"], legacy(omega)["graph"],
                                   rtol=0, atol=0)

    new = build_filters(_gamma_config(("tau", "shape")))
    assert set(new.checkpoint_state_dict()) == set(new.state_dict())
    with pytest.raises(ValueError, match="legacy"):
        new.load_checkpoint_state_dict({"network.0.weight": torch.zeros(1)})


# Training through the factory.

def test_train_filter_fits_a_gamma_filter_deterministically(reference):
    omega, subjects = reference
    runs = [train_filter(subjects[:2], omega, _gamma_config(), TRAINING) for _ in range(2)]
    (model, history), (_, again) = runs
    assert isinstance(model, FilterSet) and model.layout == "filters"
    assert history == again
    assert [entry["epoch"] for entry in history] == [1, 2, 3]
    assert all(np.isfinite(entry["train_loss_before_step"]) for entry in history)
    assert model.filters["graph"].log_tau.item() != pytest.approx(np.log(0.01), abs=1e-12)
    evaluation = evaluate_filter(model, [subjects[2]], omega)[0]
    assert evaluation["Fe_graph"].shape == omega.shape
    assert evaluation["Fe_local"] is None
    assert np.isfinite(evaluation["learned_correlation"])


def test_train_filter_fits_a_local_target_mlp(reference):
    omega, subjects = reference
    config = {"filters": {"graph": {"type": "analytical"},
                          "local": {"type": "mlp", **LEGACY}}}
    model, history = train_filter(subjects[:2], omega, config, TRAINING)
    evaluation = evaluate_filter(model, [subjects[2]], omega)[0]
    assert evaluation["Fe_graph"] is None and evaluation["Fe_local"].shape == omega.shape
    assert len(history) == 3


def test_train_filter_rejects_a_config_with_nothing_to_learn(reference):
    omega, subjects = reference
    config = {"filters": {"graph": {"type": "analytical"}, "local": {"type": "analytical"}}}
    with pytest.raises(ValueError, match="learned filter"):
        train_filter(subjects[:2], omega, config, TRAINING)


# Test 6: a saved fold of old run 13 replays through the factory.

@pytest.mark.slow
@pytest.mark.skipif(not (RUN13 / "checkpoints").is_dir(), reason="saved run 13 is not present")
def test_saved_run_13_folds_replay_through_the_factory():
    cache_path = json.loads((RUN13 / "config.json").read_text())["cache_path"]
    cache = torch.load(resolve_cache_path(RUN13, cache_path), map_location="cpu",
                       weights_only=True)
    results = torch.load(RUN13 / "results.pt", map_location="cpu", weights_only=True)
    subjects = {row["subject_id"]: prepare_spectral_subject(row) for row in cache["subjects"]}
    for fold in results["folds"][:3]:
        checkpoint = torch.load(RUN13 / "checkpoints" / Path(fold["checkpoint_path"]).name,
                                map_location="cpu", weights_only=True)
        filters = build_filters(checkpoint["model_config"])
        filters.load_checkpoint_state_dict(checkpoint["state_dict"])
        replay = evaluate_filter(filters, [subjects[fold["held_out_subject_id"]]],
                                 cache["omega"])[0]
        for key in ("analytical_prediction", "learned_prediction", "Fe_graph"):
            torch.testing.assert_close(replay[key], fold[key], rtol=1e-12, atol=1e-12)
        assert replay["learned_correlation"] == pytest.approx(fold["learned_correlation"],
                                                              abs=1e-12)


# The cache hash covers the gamma kernel, which lives outside the forward file.

def _other_kernel(omega, shape, scale, gain=1.0):
    return gain * omega * shape * scale


def test_cache_hash_covers_gamma_kernel_but_not_the_filter_classes(monkeypatch):
    before = forward_source_sha256()
    monkeypatch.setattr(gamma_module, "gamma_kernel", _other_kernel)
    assert forward_source_sha256() != before
    cache = torch.load(FIXTURE, map_location="cpu", weights_only=True)
    with pytest.raises(ValueError, match="Forward source changed"):
        validate_training_cache(cache)
    monkeypatch.undo()
    assert forward_source_sha256() == before == cache["forward_sha256"]


# A filters config runs, verifies, replays and queues like a flat one.

GRAPH_FILTERS = {
    "gamma": {"graph": {"type": "gamma", "learn": ["tau", "shape"],
                        "init": {"tau": 0.01, "gain": 1.0, "shape": 2.0}},
              "local": {"type": "analytical"}},
    "per_bin": {"graph": {"type": "per_bin", "init": {"tau": 0.01, "gain": 1.0, "shape": 2.0}},
                "local": {"type": "analytical"}},
}


@pytest.fixture(scope="module", params=sorted(GRAPH_FILTERS))
def filters_run(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("filters-run")
    filters = GRAPH_FILTERS[request.param]
    directory = run_experiment(root / request.param, cache_source=FIXTURE, filters=filters,
                               epochs=2, learning_rate=1e-2, seed=7)
    return directory, filters


def _queue(path, directory, filters, **changes):
    entry = {"results_dir": directory.name,
             "parameters": {"filters": filters, "epochs": 2, "learning_rate": 1e-2, "seed": 7,
                            **changes}}
    path.write_text(json.dumps([entry]))
    return path


def test_filters_run_saves_config_checkpoints_and_skips(filters_run, tmp_path):
    directory, filters = filters_run
    config = json.loads((directory / "config.json").read_text())
    assert config["status"] == "complete" and config["model_config"] == {"filters": filters}
    results = torch.load(directory / "results.pt", weights_only=True)
    assert results["model_config"] == {"filters": filters}
    checkpoint = torch.load(directory / results["folds"][0]["checkpoint_path"], weights_only=True)
    assert all(key.startswith("filters.graph.") for key in checkpoint["state_dict"])
    queue = _queue(tmp_path / "queue.json", directory, filters)
    assert run_experiments(queue, results_root=directory.parent) == [directory]
    changed = {**filters, "graph": {**filters["graph"], "init": {"tau": 0.02}}}
    with pytest.raises(ValueError, match="differ"):
        run_experiments(_queue(tmp_path / "other.json", directory, changed),
                        results_root=directory.parent)


def test_filters_run_rejects_damaged_weights(filters_run, tmp_path):
    directory = tmp_path / "damaged"
    shutil.copytree(filters_run[0], directory)
    results = torch.load(directory / "results.pt", weights_only=True)
    path = directory / results["folds"][0]["checkpoint_path"]
    checkpoint = torch.load(path, weights_only=True)
    name = next(key for key, value in checkpoint["state_dict"].items()
                if value.dtype.is_floating_point and "omega_grid" not in key)
    checkpoint["state_dict"][name] = checkpoint["state_dict"][name] + 0.1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="replay|artifact"):
        analyze_run(directory)


def test_filters_run_rejects_mixed_or_nested_settings(tmp_path):
    filters = GRAPH_FILTERS["gamma"]
    with pytest.raises(ValueError, match="leave them at their defaults"):
        run_experiment(tmp_path / "mixed", cache_source=FIXTURE, filters=filters,
                       hidden_sizes=(3,), epochs=2)
    with pytest.raises(ValueError, match="Nested"):
        run_experiment(tmp_path / "nested", cache_source=FIXTURE, filters=filters,
                       protocol={"inner_folds": 2})
    assert not (tmp_path / "mixed").exists() and not (tmp_path / "nested").exists()


def test_queue_entry_can_share_one_cache_and_the_cli_takes_a_queue(filters_run, tmp_path):
    directory, filters = filters_run
    queue = _queue(tmp_path / "queue.json", directory, filters)
    entry = json.loads(queue.read_text())
    entry[0]["cache_source"] = str(FIXTURE)
    queue.write_text(json.dumps(entry))
    assert run_experiments(queue, results_root=directory.parent) == [directory]
    entry[0]["cache_source"] = str(tmp_path / "missing.pt")
    queue.write_text(json.dumps(entry))
    with pytest.raises(FileNotFoundError, match="cache"):
        run_experiments(queue, results_root=directory.parent)
    assert parse_run_arguments(["--queue", str(queue)]).queue == queue
    with pytest.raises(SystemExit):
        parse_run_arguments(["--queue", str(queue), "--protocol", "p.json",
                             "--cache-source", "c.pt", "--run-dir", "r"])


def test_tuples_in_a_filters_config_survive_verification(tmp_path):
    filters = {"graph": {"type": "gamma", "learn": ("tau", "gain"),
                         "init": {"tau": 0.01, "gain": 1.0, "shape": 2.0}},
               "local": {"type": "analytical"}}
    directory = run_experiment(tmp_path / "tuples", cache_source=FIXTURE, filters=filters,
                               epochs=2, learning_rate=1e-2, seed=7)
    assert json.loads((directory / "config.json").read_text())["status"] == "complete"


# The committed ladder queue declares exactly the planned runs.

LADDER = Path(__file__).resolve().parents[2] / "configs" / "filter_ladder_runs.json"


def test_ladder_queue_declares_each_rung_at_both_rates(reference, tmp_path, monkeypatch):
    from spectrome.learning.training.queue import queue_run_arguments, queue_run_directory
    omega, _ = reference
    entries = json.loads(LADDER.read_text())
    rungs = ("gamma/cohort_tau", "gamma/cohort_tau_gain", "gamma/generalized", "per_bin")
    assert [entry["results_dir"] for entry in entries] == [
        f"{rung}/lr{rate}" for rung in rungs for rate in ("1e-3", "1e-2")]
    expected = {
        "gamma/cohort_tau": ["filters.graph.log_tau"],
        "gamma/cohort_tau_gain": ["filters.graph.log_gain", "filters.graph.log_tau"],
        "gamma/generalized": ["filters.graph.log_gain", "filters.graph.log_shape",
                              "filters.graph.log_tau"],
        "per_bin": ["filters.graph.imag", "filters.graph.real"],
    }
    root, seen = tmp_path / "root", set()
    # Resolve cache paths under an empty folder, so only the queue structure is checked.
    monkeypatch.setattr("spectrome.learning.training.queue.repo_path", lambda path: tmp_path / path)
    for entry in entries:
        rung, rate = entry["results_dir"].rsplit("/", 1)
        queue_run_directory(entry, root, seen)
        parameters = entry["parameters"]
        assert parameters["learning_rate"] == float(rate[2:])
        assert (parameters["epochs"], parameters["seed"]) == (5000, 7)
        assert parameters["filters"]["local"] == {"type": "analytical"}
        assert parameters["filters"]["graph"]["init"] == {"tau": 0.01, "gain": 1.0, "shape": 2.0}
        built = build_filters({"filters": parameters["filters"]}, omega)
        assert sorted(name for name, _ in built.named_parameters()) == expected[rung]
        assert entry["cache_source"] == "results/caches/cohort_v2.pt"
        with pytest.raises(FileNotFoundError, match="cache"):
            queue_run_arguments(entry, root / entry["results_dir"])
        without_cache = {key: value for key, value in entry.items() if key != "cache_source"}
        assert queue_run_arguments(without_cache, root / entry["results_dir"]) == parameters
