"""Small implementation checks for optional subject tau_e conditioning."""

import pytest

torch = pytest.importorskip("torch")

from spectrome.filters.mlp import FeMLP


def test_conditioned_model_uses_scaled_subject_tau_and_keeps_parameter_names():
    torch.manual_seed(7)
    model = FeMLP((3,), 100.0, tau_e_conditioned=True)
    omega = torch.tensor([10.0, 20.0], dtype=torch.float64)
    first = model(omega, {"tau_e": 0.01})
    second = model(omega, {"tau_e": 0.02})
    assert first.shape == second.shape == (2,)
    assert first.dtype == torch.complex128
    assert not torch.allclose(first, second)
    assert set(model.state_dict()) == {"omega_scale", "network.0.weight", "network.0.bias",
                                       "network.2.weight", "network.2.bias"}
