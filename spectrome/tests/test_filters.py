"""Filter package: gamma and per-bin filters, gradients, weights and training."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectrome.filters import FilterSet, GammaFilter, PerBinFilter, build_filters, gamma_kernel
from spectrome.filters import gamma as gamma_module
from spectrome.learning.data import check_cache, forward_source_sha256
from spectrome.learning.records import REPO, RESULTS, load_config, load_run
from spectrome.learning.spectra import evaluate_filter, predict_spectra, spectral_correlation
from spectrome.learning.training import train_filter

FIXTURE = Path(__file__).with_name("fixtures") / "mlp_reference_cache.pt"
RUN13 = RESULTS / "graph_mlp/sweep/h128x5_tanh_e5000_lr3e-4"
MLP = {"type": "mlp", "hidden_sizes": [4], "omega_scale": 100.0, "activation": "tanh"}
INIT = {"tau": 0.01, "gain": 1.0, "shape": 2.0}


def test_gamma_filter_at_tau_e_reproduces_the_analytical_kernel(reference):
    omega, subjects = reference
    for subject in subjects:
        tau_e = subject["parameters"]["tau_e"].item()
        kernel = GammaFilter(init={**INIT, "tau": tau_e}, learn=("tau",))(omega)
        assert kernel.dtype == torch.complex128 and kernel.shape == omega.shape
        torch.testing.assert_close(kernel, gamma_kernel(omega, 2, tau_e), rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(predict_spectra(subject, graph=kernel),
                                   predict_spectra(subject), rtol=1e-9, atol=1e-12)


def test_per_bin_starts_at_init_on_one_frequency_grid(reference):
    omega, _ = reference
    filters = build_filters({"filters": {"graph": {"type": "per_bin", "init": INIT}}}, omega)
    torch.testing.assert_close(filters(omega)["graph"], gamma_kernel(omega, 2, 0.01), rtol=0, atol=0)
    for other in (omega * 1.01, omega[:-1]):
        with pytest.raises(ValueError, match="grid"):
            filters(other)


def test_gradients_reach_every_gamma_value(reference):
    omega, subjects = reference
    gamma = GammaFilter(init={"tau": 0.01}, learn=("tau", "gain", "shape"))
    spectral_correlation(subjects[0], graph=gamma(omega)).backward()
    for name in ("log_tau", "log_gain", "log_shape"):
        grad = getattr(gamma, name).grad
        assert grad is not None and torch.isfinite(grad) and grad != 0, name


def test_gradients_reach_every_per_bin_value(reference):
    omega, subjects = reference
    per_bin = PerBinFilter(omega, gamma_kernel(omega, 2, 0.01))
    spectral_correlation(subjects[0], graph=per_bin(omega)).backward()
    for name in ("real", "imag"):
        grad = getattr(per_bin, name).grad
        assert torch.isfinite(grad).all() and (grad != 0).all(), name


def test_gradients_reach_a_local_target_mlp(reference):
    omega, subjects = reference
    torch.manual_seed(7)
    filters = build_filters({"filters": {"local": MLP}})
    values = filters(omega)
    assert values["graph"] is None and values["local"].shape == omega.shape
    spectral_correlation(subjects[0], **values).backward()
    grads = [p.grad for p in filters.parameters()]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any((g != 0).any() for g in grads)


def test_weights_round_trip(reference):
    omega, _ = reference
    config = {"filters": {"graph": MLP}}
    fitted = build_filters(config)
    state = fitted.state_dict()
    assert all(key.startswith("filters.graph.") for key in state)
    loaded = build_filters(config)
    loaded.load_state_dict(state)
    torch.testing.assert_close(loaded(omega)["graph"], fitted(omega)["graph"], rtol=0, atol=0)


def test_train_filter_fits_a_gamma_filter_deterministically(reference):
    omega, subjects = reference
    config = {"filters": {"graph": {"type": "gamma", "learn": ["tau"], "init": INIT}}}
    training = {"epochs": 3, "learning_rate": 1e-2, "seed": 7}
    (model, history), (_, again) = [train_filter(subjects[:2], omega, config, training) for _ in range(2)]
    assert isinstance(model, FilterSet)
    assert [name for name, _ in model.named_parameters()] == ["filters.graph.log_tau"]
    assert history == again
    assert [entry["epoch"] for entry in history] == [1, 2, 3]
    assert all(np.isfinite(entry["train_loss_before_step"]) for entry in history)
    assert model.filters["graph"].log_tau.item() != pytest.approx(np.log(0.01), abs=1e-12)
    evaluation = evaluate_filter(model, [subjects[2]], omega)[0]
    assert evaluation["Fe_graph"].shape == omega.shape and evaluation["Fe_local"] is None
    assert np.isfinite(evaluation["learned_correlation"])


@pytest.mark.slow
def test_saved_run_13_folds_replay():
    if not (RUN13 / "weights.pt").exists() or not (REPO / load_config(RUN13)["cache_path"]).exists():
        pytest.skip("Run 13 local weights and cache are required")
    assert len(load_run(RUN13)["results"]["folds"]) == 36


def _other_kernel(omega, shape, scale, gain=1.0):
    return gain * omega * shape * scale


def test_cache_hash_covers_gamma_kernel(monkeypatch):
    """The kernel lives outside the forward file, but a cache depends on it."""
    before = forward_source_sha256()
    monkeypatch.setattr(gamma_module, "gamma_kernel", _other_kernel)
    assert forward_source_sha256() != before
    cache = torch.load(FIXTURE, map_location="cpu", weights_only=True)
    with pytest.raises(ValueError, match="Forward source changed"):
        check_cache(cache)
    monkeypatch.undo()
    assert forward_source_sha256() == before == cache["forward_sha256"]
