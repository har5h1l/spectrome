"""Parity and gradient checks for the cohort local-alpha Torch port."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectrome.forward.network_transfer import network_transfer_local_alpha
from spectrome.forward.runforward import run_local_coupling_forward
from spectrome.filters.gamma import gamma_kernel
from spectrome.forward.network_transfer_torch import (
    evaluate_response_torch,
    local_response,
    network_transfer_local_alpha_torch,
    prepare_graph_torch,
    prepare_local_response_torch,
    run_local_coupling_forward_torch,
)


PARAMETERS = {
    "tau_e": 0.012,
    "tau_i": 0.003,
    "alpha": 0.8,
    "speed": 5.0,
    "gei": 4.0,
    "gii": 1.0,
    "tauC": 0.006,
}
W = 2 * np.pi * 10


def _synthetic_brain(nroi=6):
    rng = np.random.default_rng(100 + nroi)
    C = rng.uniform(0.05, 1, (nroi, nroi))
    C = (C + C.T) / 2
    np.fill_diagonal(C, 0)
    D = rng.uniform(10, 120, (nroi, nroi))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return SimpleNamespace(reducedConnectome=C, distance_matrix=D)


@pytest.mark.parametrize("use_smalleigs", [True, False])
def test_local_alpha_torch_matches_numpy_on_synthetic_graph(use_smalleigs):
    brain = _synthetic_brain()
    expected = network_transfer_local_alpha(brain, PARAMETERS, W, use_smalleigs)
    actual = network_transfer_local_alpha_torch(brain, PARAMETERS, W, use_smalleigs)

    assert len(actual) == len(expected) == 5
    for numpy_value, torch_value in zip(expected, actual):
        assert torch_value.dtype == torch.complex128
        np.testing.assert_allclose(torch_value.detach().numpy(), numpy_value, atol=1e-9, rtol=1e-9)


def test_local_alpha_torch_gradient_matches_finite_difference():
    brain = _synthetic_brain()
    C = torch.tensor(brain.reducedConnectome, dtype=torch.float64, requires_grad=True)
    torch_brain = SimpleNamespace(reducedConnectome=C, distance_matrix=brain.distance_matrix)
    model_out = network_transfer_local_alpha_torch(torch_brain, PARAMETERS, W)[3]
    model_out.abs().sum().backward()

    gradient = C.grad[0, 1].item()
    h = 1e-5
    plus = brain.reducedConnectome.copy()
    minus = brain.reducedConnectome.copy()
    plus[0, 1] += h
    minus[0, 1] -= h
    plus_out = network_transfer_local_alpha(
        SimpleNamespace(reducedConnectome=plus, distance_matrix=brain.distance_matrix),
        PARAMETERS,
        W,
    )[3]
    minus_out = network_transfer_local_alpha(
        SimpleNamespace(reducedConnectome=minus, distance_matrix=brain.distance_matrix),
        PARAMETERS,
        W,
    )[3]
    finite_difference = (np.abs(plus_out).sum() - np.abs(minus_out).sum()) / (2 * h)
    assert np.isfinite(gradient)
    np.testing.assert_allclose(gradient, finite_difference, atol=1e-5, rtol=1e-4)


def test_prepared_and_explicit_analytical_filter_match_default():
    brain = _synthetic_brain()
    graph = prepare_graph_torch(brain, PARAMETERS, W)
    analytical = (1 / PARAMETERS["tau_e"]**2) / (1j * W + 1 / PARAMETERS["tau_e"])**2
    expected = network_transfer_local_alpha_torch(brain, PARAMETERS, W)
    for actual in (
        evaluate_response_torch(graph, PARAMETERS),
        evaluate_response_torch(graph, PARAMETERS, analytical),
        network_transfer_local_alpha_torch(brain, PARAMETERS, W, Fe_graph=analytical),
    ):
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference)


def test_replacement_changes_only_graph_response():
    graph = prepare_graph_torch(_synthetic_brain(), PARAMETERS, W)
    filter_value = 0.4 - 0.3j
    response = evaluate_response_torch(graph, PARAMETERS, filter_value)[0]
    # Independent local expression: replacement must not enter these terms.
    alpha, te, ti = PARAMETERS["alpha"], PARAMETERS["tau_e"], PARAMETERS["tau_i"]
    gei, gii, tc = PARAMETERS["gei"], PARAMETERS["gii"], PARAMETERS["tauC"]
    fe = (1 / te**2) / (1j * W + 1 / te)**2
    fi = (gii / ti**2) / (1j * W + 1 / ti)**2
    local = (0.5 * (alpha / te) / (1j * W + alpha / te * fe)
             + 0.25 * (alpha / ti) / (1j * W + alpha / ti * fi)
             + 0.25 * gei * fe * fi / (1 + gei * fe * fi))
    q = (tc / alpha) * (1j * W + alpha / tc * filter_value * graph["eigenvalues"])
    q = torch.maximum(q.abs(), 0.05 * q.abs().max()) * torch.exp(1j * q.angle())
    torch.testing.assert_close(response * q, torch.full_like(response, local))
    assert not torch.allclose(response, evaluate_response_torch(graph, PARAMETERS)[0])
    with pytest.raises(ValueError, match="scalar"):
        evaluate_response_torch(graph, PARAMETERS, torch.ones(6))


def test_sweep_rejects_empty_frequencies_and_filter_count_mismatch():
    brain = _synthetic_brain()
    with pytest.raises(ValueError, match="at least one frequency"):
        run_local_coupling_forward_torch(brain, PARAMETERS, [])
    with pytest.raises(ValueError, match="one value per frequency"):
        run_local_coupling_forward_torch(
            brain, PARAMETERS, [8.0, 10.0], graph_filter_values=[0.4 - 0.3j]
        )


def test_torch_sweep_matches_numpy_wrapper_over_40_frequencies():
    brain = _synthetic_brain()
    frequencies = np.linspace(2, 45, 40)
    expected = run_local_coupling_forward(brain, PARAMETERS, frequencies)
    actual = run_local_coupling_forward_torch(brain, PARAMETERS, frequencies)

    for numpy_value, torch_value in zip(expected, actual):
        np.testing.assert_allclose(
            torch_value.detach().cpu().numpy(), numpy_value, atol=1e-9, rtol=1e-9
        )


@pytest.mark.parametrize("as_sequence", [False, True])
def test_filter_gradient_through_sweep_matches_finite_difference(as_sequence):
    brain = _synthetic_brain()
    freqs = [8.0, 10.0]
    components = torch.tensor([[0.4, -0.3], [0.3, -0.2]], dtype=torch.float64,
                              requires_grad=True)

    def loss(values):
        filters = torch.complex(values[:, 0], values[:, 1])
        if as_sequence:
            filters = list(filters.unbind())
        outputs = run_local_coupling_forward_torch(
            brain, PARAMETERS, freqs, graph_filter_values=filters
        )
        assert outputs[0].shape == (6, 2)
        return outputs[0].abs().sum()

    loss(components).backward()
    for index in ((0, 0), (0, 1)):
        plus, minus = components.detach().clone(), components.detach().clone()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        finite_difference = (loss(plus) - loss(minus)) / 2e-6
        torch.testing.assert_close(components.grad[index], finite_difference,
                                   atol=1e-5, rtol=1e-4)
    prepared = [prepare_graph_torch(brain, PARAMETERS, 2 * np.pi * f) for f in freqs]
    filters = torch.complex(components.detach()[:, 0], components.detach()[:, 1])
    cached = torch.stack([
        evaluate_response_torch(graph, PARAMETERS, value)[3]
        for graph, value in zip(prepared, filters)
    ], dim=1)
    uncached = run_local_coupling_forward_torch(
        brain, PARAMETERS, freqs, graph_filter_values=filters
    )[0]
    torch.testing.assert_close(cached, uncached)


@pytest.mark.parametrize("name", ["alpha", "speed"])
def test_prepared_graph_rejects_changed_parameters(name):
    parameters = {
        **PARAMETERS,
        name: torch.tensor(PARAMETERS[name], dtype=torch.float64),
    }
    graph = prepare_graph_torch(_synthetic_brain(), parameters, W)
    # Changing a local parameter does not invalidate the graph.
    evaluate_response_torch(graph, {**parameters, "tau_e": 0.015})
    # Detect in-place changes too: the graph must own a snapshot of its values.
    parameters[name].mul_(0.75)
    with pytest.raises(ValueError, match=f"{name} differs from the prepared graph"):
        evaluate_response_torch(graph, parameters)


def _old_fe(w=W, tau_e=PARAMETERS["tau_e"]):
    """The analytical excitatory kernel as the code wrote it before gamma_kernel.

    Parameters become float64 tensors before this expression runs in the model,
    so the reference does the same.
    """
    tau_e = torch.as_tensor(tau_e, dtype=torch.float64)
    return (1 / tau_e**2) / (1j * w + 1 / tau_e) ** 2


def test_gamma_kernel_reproduces_analytical_fe():
    w = torch.as_tensor(2 * np.pi * np.linspace(2, 45, 40), dtype=torch.float64)
    actual = gamma_kernel(w, 2, PARAMETERS["tau_e"])
    assert actual.dtype == torch.complex128
    # A Python-integer shape is bit-identical to the original expression.
    assert torch.equal(actual, _old_fe(w))
    # A tensor shape takes the general power path and agrees to rounding.
    tensor_shape = gamma_kernel(w, torch.tensor(2.0, dtype=torch.float64),
                                PARAMETERS["tau_e"])
    torch.testing.assert_close(tensor_shape, actual, atol=1e-12, rtol=1e-12)


def test_gamma_kernel_gain_shape_and_time_constant():
    w = torch.tensor([0.0, 100.0], dtype=torch.float64)
    # Zero frequency: |F| = gain. Large omega: |F| ~ gain * (omega * scale)^-shape.
    torch.testing.assert_close(gamma_kernel(w, 3.0, 0.01, gain=2.5)[0].abs(),
                               torch.tensor(2.5, dtype=torch.float64))
    expected = 2.5 * (1 + (100.0 * 0.01) ** 2) ** (-3.0 / 2)
    torch.testing.assert_close(gamma_kernel(w, 3.0, 0.01, gain=2.5)[1].abs(),
                               torch.tensor(expected, dtype=torch.float64))


def test_local_response_reproduces_cached_htotal():
    graph = prepare_graph_torch(_synthetic_brain(), PARAMETERS, W)
    response = prepare_local_response_torch(graph, PARAMETERS)
    actual = local_response(response["Fe_analytical"], response["Fi"], response["Hid"],
                            response["gei"], response["alpha_over_tau_e"], response["w"])
    torch.testing.assert_close(actual, response["Htotal"], atol=1e-14, rtol=1e-14)
    # Independent local expression, as in test_replacement_changes_only_graph_response.
    alpha, te, ti = PARAMETERS["alpha"], PARAMETERS["tau_e"], PARAMETERS["tau_i"]
    gei, gii = PARAMETERS["gei"], PARAMETERS["gii"]
    fe = _old_fe()
    fi = (gii / ti**2) / (1j * W + 1 / ti) ** 2
    expected = (0.5 * (alpha / te) / (1j * W + alpha / te * fe)
                + 0.25 * (alpha / ti) / (1j * W + alpha / ti * fi)
                + 0.25 * gei * fe * fi / (1 + gei * fe * fi))
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=torch.complex128))


def test_explicit_analytical_fe_local_reproduces_default():
    graph = prepare_graph_torch(_synthetic_brain(), PARAMETERS, W)
    expected = evaluate_response_torch(graph, PARAMETERS)
    fe = torch.as_tensor(_old_fe(), dtype=torch.complex128)
    for actual in (evaluate_response_torch(graph, PARAMETERS, Fe_local=fe),
                   evaluate_response_torch(graph, PARAMETERS, fe, Fe_local=fe)):
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, atol=1e-12, rtol=1e-12)


def test_fe_local_changes_only_local_terms_and_carries_gradient():
    graph = prepare_graph_torch(_synthetic_brain(), PARAMETERS, W)
    baseline = evaluate_response_torch(graph, PARAMETERS)[0]
    fe = torch.tensor(0.4 - 0.3j, dtype=torch.complex128)
    changed = evaluate_response_torch(graph, PARAMETERS, Fe_local=fe)[0]
    assert not torch.allclose(changed, baseline)
    # The graph term still uses the analytical kernel, so the response ratio is
    # the same for every mode: it scales by the local-terms ratio alone.
    response = prepare_local_response_torch(graph, PARAMETERS)
    local_ratio = local_response(
        fe, response["Fi"], response["Hid"], response["gei"],
        response["alpha_over_tau_e"], response["w"]) / response["Htotal"]
    torch.testing.assert_close(changed / baseline, torch.full_like(changed, local_ratio.item()))

    real = torch.tensor([0.4, -0.3], dtype=torch.float64, requires_grad=True)
    out = evaluate_response_torch(graph, PARAMETERS,
                                  Fe_local=torch.complex(real[0], real[1]))[3]
    out.abs().sum().backward()
    assert torch.isfinite(real.grad).all() and real.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="scalar"):
        evaluate_response_torch(graph, PARAMETERS, Fe_local=torch.ones(6))
