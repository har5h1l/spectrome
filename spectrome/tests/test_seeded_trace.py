"""Bit-for-bit regression of one seeded MLP fit against a saved reference trace.

Checks initialization, gradients, Adam state, weight updates and final scores
on the small tracked fixture cache; any numerical drift in training fails here.
The comparison is bit-exact, so it runs only on the Torch version that recorded
the trace (see ``runtime`` in the fixture) and skips elsewhere.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectrome.filters import mlp as mlp_module
from spectrome.learning.data import prepare_spectral_subject
from spectrome.learning.spectra import evaluate_filter
from spectrome.learning.training.training import train_filter

FIXTURES = Path(__file__).with_name("fixtures")


@pytest.fixture
def reference_cache():
    return torch.load(FIXTURES / "mlp_reference_cache.pt", map_location="cpu", weights_only=True)


def _state_as_lists(state):
    return {name: value.detach().cpu().tolist() for name, value in state.items()}


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
def test_seeded_fit_matches_reference_trace(reference_cache, monkeypatch, activation):
    """Match initialization, gradients, Adam state, updates, and final scores."""
    trace_path = FIXTURES / "mlp_reference_trace.json"
    recorded = json.loads(trace_path.read_text())["runtime"]["torch"]
    if torch.__version__.split("+")[0] != recorded:
        pytest.skip(f"bit-exact trace was recorded with torch {recorded}; this is {torch.__version__}")
    reference = json.loads(trace_path.read_text())["activations"][activation]
    subjects = {row["subject_id"]: prepare_spectral_subject(row)
                for row in reference_cache["subjects"]}
    fixture = json.loads(trace_path.read_text())["fixture"]
    training = [subjects[value] for value in fixture["training_subject_ids"]]
    held_out = subjects[fixture["held_out_subject_id"]]

    models = []
    initial_states = []
    optimizer_steps = []
    original_model = mlp_module.FeMLP
    original_adam = torch.optim.Adam

    def capture_model(*args, **kwargs):
        model = original_model(*args, **kwargs)
        models.append(model)
        initial_states.append(_state_as_lists(model.state_dict()))
        return model

    class RecordingAdam(original_adam):
        def __init__(self, parameters, **kwargs):
            super().__init__(parameters, **kwargs)
            assert not self.state

        def step(self, *args, **kwargs):
            model = models[-1]
            names = {parameter: name for name, parameter in model.named_parameters()}
            gradients = {
                names[parameter]: parameter.grad.detach().cpu().tolist()
                for group in self.param_groups for parameter in group["params"]
            }
            result = super().step(*args, **kwargs)
            state = {}
            for group in self.param_groups:
                for parameter in group["params"]:
                    name = names[parameter]
                    state[name] = {
                        key: (value.detach().cpu().tolist() if torch.is_tensor(value) else value)
                        for key, value in self.state[parameter].items()
                    }
            optimizer_steps.append({
                "gradients": gradients,
                "optimizer_state": state,
                "model_state": _state_as_lists(model.state_dict()),
            })
            return result

    monkeypatch.setattr("spectrome.filters.mlp.FeMLP", capture_model)
    monkeypatch.setattr(torch.optim, "Adam", RecordingAdam)
    model, history = train_filter(
        training, reference_cache["omega"],
        {"filters": {"graph": {"type": "mlp", **fixture["model"], "activation": activation}}},
        {
            "epochs": fixture["training"]["steps"],
            "learning_rate": fixture["training"]["learning_rate"],
            "seed": fixture["training"]["seed"],
        },
    )

    assert initial_states == [reference["model_state_before_training"]]
    assert len(optimizer_steps) == fixture["training"]["steps"]
    for index, actual in enumerate(optimizer_steps):
        expected = reference["steps"][index]
        assert actual["gradients"] == expected["gradients_before_step"]
        assert actual["optimizer_state"] == expected["optimizer_state_after_step"]
        assert actual["model_state"] == expected["model_state_after_step"]
        assert history[index] == {
            "epoch": index + 1,
            "train_loss_before_step": expected["loss_before_step"],
        }

    evaluation = evaluate_filter(model, [held_out], reference_cache["omega"])[0]
    actual_filter = evaluation["Fe_graph"]
    final = reference["final"]
    np.testing.assert_array_equal(actual_filter.real.numpy(), final["learned_filter"]["real"])
    np.testing.assert_array_equal(actual_filter.imag.numpy(), final["learned_filter"]["imaginary"])
    np.testing.assert_array_equal(evaluation["learned_prediction"].numpy(),
                                  np.asarray(final["learned_prediction"]["real"]) +
                                  1j * np.asarray(final["learned_prediction"]["imaginary"]))
    assert evaluation["learned_correlation"] == final["learned_score"]
    assert evaluation["analytical_correlation"] == final["analytical_score"]
