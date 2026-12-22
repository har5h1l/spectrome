"""The batched training step equals scoring one subject at a time."""

import pytest

torch = pytest.importorskip("torch")

from spectrome.filters import build_filters
from spectrome.learning.spectra import batch_correlations, stack_subjects, subject_correlation
from spectrome.tests.test_filters import reference  # noqa: F401

MLP = {"type": "mlp", "hidden_sizes": [8, 8], "omega_scale": 283.0, "harmonics": 4}
GAMMA = {"type": "gamma", "learn": ["tau", "gain", "shape"]}
CONFIGS = {
    "graph mlp": {"graph": MLP},
    "shared mlp": {"graph": MLP, "local": {"type": "shared"}},
    "separate mlps": {"graph": MLP, "local": MLP},
    "tau_e mlp": {"graph": {**MLP, "tau_e_conditioned": True}},
    "local mlp": {"local": MLP},
    "local mlp correction": {"local": {**MLP, "form": "correction"}},
    "tau_e mlp correction": {"local": {**MLP, "form": "correction", "tau_e_conditioned": True}},
    "graph mlp correction": {"graph": {**MLP, "form": "correction"}},
    "joint correction": {"graph": {**MLP, "form": "correction"}, "local": {**MLP, "form": "correction"}},
    "per-bin": {"graph": {"type": "per_bin"}},
    "local per-bin": {"local": {"type": "per_bin"}},
    "local per-bin correction": {"local": {"type": "per_bin", "form": "correction"}},
    "gamma": {"graph": GAMMA},
}


def _scores_and_gradients(model, score):
    model.zero_grad()
    scores = score()
    (1 - scores.mean()).backward()
    return scores.detach(), [parameter.grad.clone() for parameter in model.parameters()]


@pytest.mark.parametrize("count", [1, None])
@pytest.mark.parametrize("name", CONFIGS)
def test_batch_matches_single_subject_scores_and_gradients(reference, name, count):
    omega, subjects = reference
    subjects = subjects[:count]
    torch.manual_seed(7)
    model = build_filters({"filters": CONFIGS[name]}, omega)
    with torch.no_grad():  # move corrections away from zero so every layer has a gradient
        for parameter in model.parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
    batch = stack_subjects(subjects)
    scores, gradients = _scores_and_gradients(
        model, lambda: batch_correlations(batch, model(omega, batch["parameters"])))
    expected_scores, expected_gradients = _scores_and_gradients(model, lambda: torch.stack([
        subject_correlation(subject, model(omega, subject["parameters"])) for subject in subjects]))
    assert scores.shape == (len(subjects),)
    torch.testing.assert_close(scores, expected_scores, rtol=0, atol=1e-13)
    for gradient, expected in zip(gradients, expected_gradients):
        assert expected.abs().max() > 0
        torch.testing.assert_close(gradient, expected, rtol=1e-10, atol=1e-13)


def test_stacking_rejects_subjects_that_do_not_align(reference):
    first, second = reference[1][:2]
    response = second["spectral_response"]
    for changed in ({**second, "observed_regions": second["observed_regions"].flip(0)},
                    {**second, "spectral_response": {**response, "K": response["K"] - 1}}):
        with pytest.raises(ValueError, match="must share"):
            stack_subjects([first, changed])
    with pytest.raises(ValueError, match="must not be empty"):
        stack_subjects([])
