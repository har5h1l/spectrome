"""Filter package: gamma and per-bin filters, the factory, layouts and training."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectrome.filters import (
    FilterSet,
    GammaFilter,
    PerBinFilter,
    build_filters,
    gamma_kernel,
)
from spectrome.filters import gamma as gamma_module
from spectrome.learning.data.data import prepare_spectral_subject
from spectrome.learning.data.helpers import forward_source_sha256, validate_training_cache
from spectrome.learning.spectra import evaluate_filter, predict_spectra, subject_correlation
from spectrome.learning.training.training import train_filter

FIXTURE = Path(__file__).with_name("fixtures") / "mlp_reference_cache.pt"
from spectrome.learning.paths import COHORT_CACHE, RESULTS
from spectrome.learning.analysis.loading import load_loocv_run, load_run_config

RUN13 = RESULTS / "graph_mlp/sweep/h128x5_tanh_e5000_lr3e-4"
MLP = {"type": "mlp", "hidden_sizes": [4], "omega_scale": 100.0, "activation": "tanh"}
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
                                         "local": {"type": "mlp", **MLP}}})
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

def test_conditioned_mlp_needs_the_subject_tau_e(reference):
    omega, subjects = reference
    filters = build_filters({"filters": {"graph": {**MLP, "tau_e_conditioned": True}}})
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
    ({"filters": {}, "hidden_sizes": [4]}, "only filters"),
    ({"hidden_sizes": [4]}, "only filters"),
])
def test_factory_rejects_bad_configs(config, message):
    with pytest.raises(ValueError, match=message):
        build_filters(config)


def test_canonical_weights_round_trip(reference):
    omega, _ = reference
    config = {"filters": {"graph": MLP}}
    fitted = build_filters(config)
    state = fitted.state_dict()
    assert all(key.startswith("filters.graph.") for key in state)
    loaded = build_filters(config)
    loaded.load_state_dict(state)
    torch.testing.assert_close(loaded(omega)["graph"], fitted(omega)["graph"], rtol=0, atol=0)


# Training through the factory.

def test_train_filter_fits_a_gamma_filter_deterministically(reference):
    omega, subjects = reference
    runs = [train_filter(subjects[:2], omega, _gamma_config(), TRAINING) for _ in range(2)]
    (model, history), (_, again) = runs
    assert isinstance(model, FilterSet) and list(model.filters) == ["graph"]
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
                          "local": {"type": "mlp", **MLP}}}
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
def test_saved_run_13_folds_replay_through_the_factory():
    if not COHORT_CACHE.exists() or not (RUN13 / "weights.pt").exists():
        pytest.skip("Run 13 local weights and cache are required")
    results, _ = load_loocv_run(RUN13, load_run_config(RUN13))
    assert len(results["folds"]) == 36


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
