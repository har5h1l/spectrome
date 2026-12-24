"""Bounded checks for positional encoding and learned filter routing."""

import math

import pytest
import torch

from spectrome.filters import FeMLP, build_filters
from spectrome.filters.mlp import encode_frequency
from spectrome.learning.spectra import spectral_correlation
from spectrome.learning.training import run_loocv
from spectrome.tests.conftest import loocv_settings


def test_encoding_matches_hand_values_and_interleaves_harmonics():
    x = torch.tensor([0.4], dtype=torch.float64)
    expected = torch.tensor([[0.4, math.sin(0.4 * math.pi), math.cos(0.4 * math.pi),
                             math.sin(0.8 * math.pi), math.cos(0.8 * math.pi)]], dtype=torch.float64)
    torch.testing.assert_close(encode_frequency(x, 2), expected, rtol=0, atol=1e-15)
    torch.testing.assert_close(encode_frequency(x, 0), x[:, None], rtol=0, atol=0)
    assert FeMLP([32], 100, harmonics=8).network[0].in_features == 17


def test_zero_harmonics_preserves_seeded_network_exactly():
    omega = torch.linspace(1, 280, 40, dtype=torch.float64)
    torch.manual_seed(7)
    original = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(),
                                   torch.nn.Linear(32, 2)).double()
    torch.manual_seed(7)
    model = FeMLP([32], 2 * math.pi * 45, harmonics=0)
    for name, parameter in original.state_dict().items():
        torch.testing.assert_close(model.network.state_dict()[name], parameter, rtol=0, atol=0)
    components = original((omega / (2 * math.pi * 45)).unsqueeze(-1))
    expected = torch.complex(components[:, 0], components[:, 1])
    torch.testing.assert_close(model(omega), expected, rtol=0, atol=0)


def joint_config(sharing):
    graph = {"type": "mlp", "hidden_sizes": [4], "omega_scale": 2 * math.pi * 45, "harmonics": 8}
    return {"filters": {"graph": graph, "local": {"type": "shared"} if sharing else dict(graph)}}


@pytest.mark.parametrize("sharing", [True, False])
def test_joint_model_gradients_and_state_round_trip(reference, sharing):
    omega, subjects = reference
    torch.manual_seed(7)
    config = joint_config(sharing)
    model = build_filters(config)
    calls = []
    hook = model.filters["graph"].register_forward_hook(lambda *args: calls.append(1))
    filters = model(omega)
    hook.remove()
    assert calls == [1]
    assert (filters["graph"] is filters["local"]) == sharing
    if sharing:
        assert set(model.filters) == {"graph"}
    else:
        assert set(model.filters) == {"graph", "local"}
        graph = set(model.filters["graph"].parameters())
        local = set(model.filters["local"].parameters())
        assert graph.isdisjoint(local) and len(graph) == len(local)
        assert not torch.equal(filters["graph"], filters["local"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = 1 - spectral_correlation(subjects[0], **filters)
    loss.backward()
    layers = [module.network[0].weight for module in model.filters.values()]
    before = [parameter.detach().clone() for parameter in layers]
    for parameter in layers:
        assert torch.isfinite(parameter.grad).all() and (parameter.grad != 0).all()
    optimizer.step()
    for parameter, original in zip(layers, before):
        assert not torch.equal(parameter, original)
    loaded = build_filters(config)
    loaded.load_state_dict(model.state_dict())
    loaded_values = loaded(omega)
    for target, expected in model(omega).items():
        torch.testing.assert_close(loaded_values[target], expected, rtol=0, atol=0)
    assert (loaded_values["graph"] is loaded_values["local"]) == sharing


@pytest.mark.parametrize("sharing", [True, False])
def test_single_weights_file_and_both_dense_slots(small_cache, tmp_path, sharing):
    training = loocv_settings(epochs=1)["training_config"]
    results = run_loocv(small_cache, tmp_path, joint_config(sharing), training)
    weights = torch.load(tmp_path / "weights.pt", weights_only=True)
    assert len(weights["folds"]) == len(results["folds"]) == 3
    for fold in results["folds"]:
        dense = fold["dense_filter"]
        assert dense["frequencies_hz"].shape == (431,)
        subject_id = fold["held_out_subject_id"]
        graph, local = dense["Fe_graph"][subject_id], dense["Fe_local"][subject_id]
        assert torch.isfinite(graph).all() and torch.isfinite(local).all()
        assert torch.equal(graph, local) == sharing
        keys = weights["folds"][fold["fold"]]["state_dict"]
        assert any(name.startswith("filters.local.") for name in keys) != sharing
