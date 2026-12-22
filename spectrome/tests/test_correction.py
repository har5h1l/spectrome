"""The correction form starts at the analytical model and changes one slot."""

import pytest

torch = pytest.importorskip("torch")

from spectrome.filters import build_filters, display_name, gamma_kernel, normalize_config
from spectrome.learning.spectra import predict_spectra, subject_correlation
from spectrome.learning.training.loocv import run_loocv
from spectrome.learning.training.settings import normalize_candidates
from spectrome.learning.training.training import train_filter
from spectrome.tests.test_cohort_training import fit_settings
from spectrome.tests.test_filters import reference  # noqa: F401
from spectrome.tests.test_training_analysis import records, run_entry, small_cache  # noqa: F401

OPTIONS = {
    "mlp": {"type": "mlp", "hidden_sizes": [8, 8], "omega_scale": 283.0, "harmonics": 4,
            "form": "correction"},
    "per_bin": {"type": "per_bin", "form": "correction"},
}


def config(kind, slot):
    return {"filters": {slot: dict(OPTIONS[kind])}}


@pytest.mark.parametrize("slot", ["graph", "local"])
@pytest.mark.parametrize("kind", ["mlp", "per_bin"])
def test_correction_starts_at_the_analytical_model(reference, kind, slot):
    omega, subjects = reference
    model = build_filters(config(kind, slot), omega)
    assert model.context_keys == ("tau_e",)
    other = "local" if slot == "graph" else "graph"
    for subject in subjects:
        filters = model(omega, subject["parameters"])
        assert filters[other] is None
        assert torch.equal(filters[slot], gamma_kernel(omega, 2, subject["parameters"]["tau_e"]))
        torch.testing.assert_close(predict_spectra(subject, filters), predict_spectra(subject),
                                   rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("kind", ["mlp", "per_bin"])
def test_delta_is_shared_and_multiplies_each_subjects_kernel(reference, kind):
    omega, subjects = reference
    model = build_filters(config(kind, "local"), omega)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1)
    deltas = [model(omega, subject["parameters"])["local"]
              / gamma_kernel(omega, 2, subject["parameters"]["tau_e"]) - 1 for subject in subjects]
    assert deltas[0].abs().max() > 0.01
    for delta in deltas[1:]:
        torch.testing.assert_close(delta, deltas[0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("slot", ["graph", "local"])
def test_gradients_reach_every_layer_after_the_first_update(reference, slot):
    omega, subjects = reference
    model = build_filters(config("mlp", slot))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(2):
        optimizer.zero_grad()
        subject = subjects[0]
        (1 - subject_correlation(subject, model(omega, subject["parameters"]))).backward()
        weights = [layer.weight for layer in model.filters[slot].delta.network if hasattr(layer, "weight")]
        # The zero output layer blocks the hidden layers for the first step only.
        assert [bool(weight.grad.abs().sum() > 0) for weight in weights] == [step == 1, step == 1, True]
        optimizer.step()


@pytest.mark.parametrize("kind", ["mlp", "per_bin"])
def test_first_loss_is_the_analytical_loss(reference, kind):
    omega, subjects = reference
    _, history = train_filter(subjects[:2], omega, config(kind, "local"),
                              {"epochs": 3, "learning_rate": 1e-3, "seed": 7})
    analytical = 1 - sum(subject_correlation(subject).item() for subject in subjects[:2]) / 2
    assert history[0]["train_loss_before_step"] == pytest.approx(analytical, abs=1e-12)
    assert history[-1]["train_loss_before_step"] < analytical


def test_saved_correction_run_replays_and_exports_the_full_filter(small_cache, run_entry, tmp_path):
    from spectrome.learning import run
    from spectrome.learning.analysis.index import run_row
    from spectrome.learning.training.experiments import verify_completed

    entry = {**run_entry, "id": "test/correction", "model_config": {
        "filters": normalize_config(config("mlp", "local"))}}
    directory = run.run_experiment(tmp_path / entry["id"], entry)
    verify_completed(entry, tmp_path)
    row = run_row(tmp_path, directory)
    assert (row["graph_filter"], row["local_filter"], row["form"]) == ("analytical", "mlp", "correction")
    assert row["filter"] == "MLP correction local" and row["local_harmonics"] == 4
    fold = torch.load(directory / "results.pt", weights_only=True)["folds"][0]
    dense = fold["dense_filter"]["Fe_local"][fold["held_out_subject_id"]]
    subject, = [s for s in small_cache["subjects"] if s["subject_id"] == fold["held_out_subject_id"]]
    hz = fold["dense_filter"]["frequencies_hz"]
    kernel = gamma_kernel(2 * torch.pi * hz, 2, subject["parameters"]["tau_e"])
    assert not torch.allclose(dense, kernel) and torch.allclose(dense, kernel, atol=0.2)


def test_joint_correction_saves_both_slots(small_cache, tmp_path):
    both = {"filters": {"graph": dict(OPTIONS["mlp"]), "local": dict(OPTIONS["mlp"])}}
    results = run_loocv(small_cache, tmp_path, **{**fit_settings(epochs=2), "model_config": both})
    assert all(fold["Fe_graph"] is not None and fold["Fe_local"] is not None for fold in results["folds"])


def test_form_validation_and_free_configs_stay_unchanged():
    mlp = {key: value for key, value in OPTIONS["mlp"].items() if key != "form"}
    free = normalize_config({"filters": {"graph": mlp}})
    assert "form" not in free["graph"]
    assert normalize_config({"filters": {"graph": {**mlp, "form": "free"}}}) == free
    assert display_name(config("per_bin", "local")) == "Per-bin correction local"
    for options, message in (({**mlp, "form": "residual"}, "free or correction"),
                             ({**OPTIONS["per_bin"], "init": {}}, "no init"),
                             ({"type": "gamma", "learn": ["tau"], "form": "correction"}, "unknown gamma")):
        with pytest.raises(ValueError, match=message):
            normalize_config({"filters": {"local": options}})
    with pytest.raises(ValueError, match="correction models"):
        normalize_candidates([{"candidate_id": "x", "model_config": config("mlp", "graph"),
                               "training_config": {"epochs": 1, "learning_rate": 0.1}}], 7)
    with pytest.raises(ValueError, match="requires the subject's tau_e"):
        build_filters(config("mlp", "graph"))(torch.ones(3))
