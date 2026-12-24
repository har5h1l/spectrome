"""Chronological loading and bounded LOOCV checks with real cohort records."""

from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.io import loadmat

torch = pytest.importorskip("torch")

from spectrome.filters import build_filters
from spectrome.forward import network_transfer_torch as nt
from spectrome.forward.network_transfer import network_transfer_local_alpha
from spectrome.learning import data
from spectrome.learning.data import COHORT_PREPROCESSING_ID, build_cache, prepare_subject
from spectrome.learning.spectra import (
    predict_spectra, regional_correlations, spectral_correlation, transform_spectra,
)
from spectrome.learning.training import run_loocv
from spectrome.tests.conftest import loocv_settings
from spectrome.tests.test_historical_torch_parity import DATA, FREQS, prepared_brain


def saved_weights(directory, number):
    return torch.load(directory / "weights.pt", weights_only=True)["folds"][number]


def full_spectra(subject, graph=None, local=None):
    """Independent reference: run the raw cached subject through the forward model per frequency."""
    outputs = [nt.evaluate_response_torch(
        graph_dict, subject["parameters"], None if graph is None else graph[index],
        Fe_local=None if local is None else local[index], compute_fc=False)[3]
        for index, graph_dict in enumerate(subject["graphs"])]
    return torch.stack(outputs, dim=-1)[subject["observed_regions"]]


def raw_correlation(subject, **filters):
    target = transform_spectra(subject["empirical_meg"])
    return regional_correlations(full_spectra(subject, **filters), target, target.norm(dim=-1)).mean()


def test_chronological_cohort_uses_one_exclusion_rule(records):
    raw_c = loadmat(DATA / "individual_subjects.mat")["A_all_subjs_final"]
    raw_meg = loadmat(DATA / "freqMEGdata.mat")["freqMEGdata"].ravel()
    raw_p = loadmat(DATA / "SCFC_opparam_individual.mat")["output"].ravel()
    indices = [i for i, (m, p) in enumerate(zip(raw_meg, raw_p))
               if m["psd"].size and p["param"].size]
    assert len(records) == len(indices) == 36
    assert len({record["subject_id"] for record in records}) == len(records)
    assert [record["provenance"]["raw_connectivity_index"] for record in records] == indices
    for record, index in zip(records, indices):
        assert "split" not in record
        assert record["mapping_verified"] is True
        assert record["provenance"]["raw_meg_index"] == index
        assert record["provenance"]["raw_param_index"] == index
        assert record["provenance"]["excluded_original_indices"] == [21, 22, 28]
        np.testing.assert_array_equal(record["empirical_meg"], raw_meg[index]["psd"])
        np.testing.assert_array_equal(list(record["parameters"].values()), raw_p[index]["param"][:, 0])
    # Check a retained record after the first exclusions, using its original C
    # slice rather than its compacted position. Preserve the notebook operator.
    record = records[21]
    assert record["provenance"]["raw_connectivity_index"] == 23
    D = np.genfromtxt(DATA / "mean80_fiberlength.csv", delimiter=",")
    expected = prepared_brain(raw_c[:, :, 23], D)
    np.testing.assert_allclose(record["brain"].reducedConnectome, expected.reducedConnectome)
    np.testing.assert_array_equal(record["brain"].distance_matrix, expected.distance_matrix)


def test_partial_missing_record_fails_instead_of_realigning(monkeypatch):
    original_loadmat = data.loadmat

    def broken_parameters(path):
        contents = original_loadmat(path)
        if Path(path).name == "SCFC_opparam_individual.mat":
            contents["output"]["param"][0, 23] = np.empty((0, 0))
        return contents

    monkeypatch.setattr(data, "loadmat", broken_parameters)
    with pytest.raises(ValueError, match="Record 23"):
        data.prepare_cohort()


@pytest.mark.slow
def test_full_default_cache_and_chronological_analytical_baseline(tmp_path):
    path = tmp_path / "full_data.pt"
    build_cache(path)
    cache = torch.load(path, weights_only=True)
    assert cache["preprocessing_id"] == COHORT_PREPROCESSING_ID
    assert len(cache["subjects"]) == 36
    torch.testing.assert_close(cache["frequencies_hz"], torch.from_numpy(FREQS))
    for subject in cache["subjects"]:
        assert "split" not in subject
        assert len(subject["graphs"]) == 40
        assert subject["empirical_meg"].shape == (68, 40)
        assert all(value.device.type == "cpu" and not value.requires_grad
                   for graph in subject["graphs"] for value in graph.values()
                   if torch.is_tensor(value))
        prediction = predict_spectra(prepare_subject(subject))
        assert prediction.shape == (68, 40) and torch.isfinite(prediction).all()
    # Independently evaluate a record after exclusions on its original slice.
    subject = cache["subjects"][21]
    index = subject["provenance"]["raw_connectivity_index"]
    assert index == 23
    C = loadmat(DATA / "individual_subjects.mat")["A_all_subjs_final"][:, :, index]
    D = np.genfromtxt(DATA / "mean80_fiberlength.csv", delimiter=",")
    brain = prepared_brain(C, D)
    parameters = {name: value.item() for name, value in subject["parameters"].items()}
    reference = np.stack([network_transfer_local_alpha(brain, parameters, 2 * np.pi * f)[3][:68]
                          for f in FREQS], axis=-1)
    np.testing.assert_allclose(predict_spectra(prepare_subject(subject)).numpy(), reference,
                               atol=1e-9, rtol=1e-9)


def test_loocv_folds_fresh_models_and_reload(small_cache, monkeypatch, tmp_path):
    initial_parameters, optimizers = [], []
    original_adam = torch.optim.Adam

    class RecordingAdam(original_adam):
        def __init__(self, parameters, **kwargs):
            parameters = list(parameters)
            initial_parameters.append([p.detach().clone() for p in parameters])
            super().__init__(parameters, **kwargs)
            assert not self.state
            optimizers.append(self)

    monkeypatch.setattr(torch.optim, "Adam", RecordingAdam)
    before = small_cache["subjects"][0]["parameters"]["alpha"].clone()
    result = run_loocv(small_cache, tmp_path, **loocv_settings())
    ids = [subject["subject_id"] for subject in small_cache["subjects"]]
    assert len(result["folds"]) == len(optimizers) == len(ids)
    assert [fold["held_out_subject_id"] for fold in result["folds"]] == ids
    for initial in initial_parameters[1:]:
        for actual, expected in zip(initial, initial_parameters[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    parameter_ids = [{id(p) for p in opt.param_groups[0]["params"]} for opt in optimizers]
    assert not parameter_ids[0] & parameter_ids[1]
    for index, fold in enumerate(result["folds"]):
        assert set(fold["training_subject_ids"]) == set(ids) - {ids[index]}
        assert len(fold["history"]) == fold["trained_epochs"] == 2
        weights = saved_weights(tmp_path, fold["fold"])
        model = build_filters(weights["model_config"])
        model.load_state_dict(weights["state_dict"])
        subject = small_cache["subjects"][index]
        with torch.no_grad():
            predicted = full_spectra(subject, **model(small_cache["omega"], subject["parameters"]))
        torch.testing.assert_close(predicted, fold["learned_prediction"])
    saved = torch.load(tmp_path / "results.pt", weights_only=True)
    assert saved["mean_correlation_difference"] == pytest.approx(
        np.mean([fold["correlation_difference"] for fold in result["folds"]]))
    torch.testing.assert_close(before, small_cache["subjects"][0]["parameters"]["alpha"])


def test_held_out_targets_cannot_change_its_trained_weights(small_cache, tmp_path):
    settings = loocv_settings()
    before = run_loocv(small_cache, tmp_path / "before", **settings)
    held_out = small_cache["subjects"][0]
    held_out["empirical_meg"] = held_out["empirical_meg"].flip(-1)
    after = run_loocv(small_cache, tmp_path / "after", **settings)
    first = saved_weights(tmp_path / "before", 1)
    second = saved_weights(tmp_path / "after", 1)
    assert before["folds"][0]["history"] == after["folds"][0]["history"]
    for name in first["state_dict"]:
        torch.testing.assert_close(first["state_dict"][name], second["state_dict"][name], rtol=0, atol=0)


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
def test_prepared_spectra_and_gradients_match_full_response(small_cache, activation, monkeypatch):
    subject = small_cache["subjects"][0]
    prepared = prepare_subject(subject)
    mlp = {"type": "mlp", "hidden_sizes": [4], "omega_scale": 100, "activation": activation}
    torch.manual_seed(7)
    model = build_filters({"filters": {"graph": mlp, "local": mlp}})
    values = model(small_cache["omega"], subject["parameters"])

    def unexpected_fc(*args, **kwargs):
        pytest.fail("Spectral prediction must omit forward step 4 (FC)")

    monkeypatch.setattr(nt, "compute_fc_torch", unexpected_fc)
    torch.testing.assert_close(predict_spectra(prepared), full_spectra(subject), atol=1e-12, rtol=1e-12)
    for slots in (("graph",), ("local",), ("graph", "local")):
        filters = {slot: values[slot] for slot in slots}
        parameters = tuple(p for slot in slots for p in model.filters[slot].parameters())
        torch.testing.assert_close(predict_spectra(prepared, **filters), full_spectra(subject, **filters),
                                   atol=1e-12, rtol=1e-12)
        reference_loss = 1 - raw_correlation(subject, **filters)
        fast_loss = 1 - spectral_correlation(prepared, **filters)
        torch.testing.assert_close(fast_loss, reference_loss, atol=1e-12, rtol=1e-12)
        reference_grad = torch.autograd.grad(reference_loss, parameters, retain_graph=True)
        fast_grad = torch.autograd.grad(fast_loss, parameters, retain_graph=True)
        for actual, expected in zip(fast_grad, reference_grad):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    assert nt.evaluate_response_torch(subject["graphs"][0], subject["parameters"],
                                      compute_fc=False)[4] is None
    assert "spectral_response" not in subject


def test_final_training_scores_and_portable_weights(small_cache, tmp_path):
    directory = tmp_path / "original"
    result = run_loocv(small_cache, directory, **loocv_settings(activation="sigmoid"))
    moved = tmp_path / "moved"
    shutil.move(directory, moved)
    for fold in result["folds"]:
        weights = saved_weights(moved, fold["fold"])
        model = build_filters(weights["model_config"])
        model.load_state_dict(weights["state_dict"])
        training = [subject for subject in small_cache["subjects"]
                    if subject["subject_id"] in fold["training_subject_ids"]]
        with torch.no_grad():
            learned = torch.stack([raw_correlation(
                subject, **model(small_cache["omega"], subject["parameters"]))
                for subject in training]).mean()
            analytical = torch.stack([raw_correlation(subject) for subject in training]).mean()
        assert fold["learned_training_correlation"] == pytest.approx(learned.item(), abs=1e-12)
        assert fold["analytical_training_correlation"] == pytest.approx(analytical.item(), abs=1e-12)
    assert saved_weights(moved, 1)["model_config"]["filters"]["graph"]["activation"] == "sigmoid"
