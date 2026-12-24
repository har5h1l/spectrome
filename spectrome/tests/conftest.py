"""Fixtures shared by the learning tests."""

import hashlib
from pathlib import Path

import pytest
import torch

from spectrome.learning.data import build_cache, prepare_cohort, prepare_subject

FIXTURE_CACHE = Path(__file__).with_name("fixtures") / "mlp_reference_cache.pt"


def loocv_settings(epochs=2, activation="tanh"):
    """Settings of a tiny graph MLP, in the shape a loaded experiment entry has."""
    return {
        "model_config": {"filters": {
            "graph": {"type": "mlp", "hidden_sizes": [4], "omega_scale": 100,
                      "activation": activation, "tau_e_conditioned": False, "harmonics": 0},
            "local": {"type": "analytical"},
        }},
        "training_config": {"epochs": epochs, "learning_rate": 0.001, "seed": 7},
    }


@pytest.fixture(scope="session")
def reference():
    """The frequency grid and prepared subjects of the small tracked cache."""
    cache = torch.load(FIXTURE_CACHE, map_location="cpu", weights_only=True)
    return cache["omega"], [prepare_subject(subject) for subject in cache["subjects"]]


@pytest.fixture(scope="session")
def records():
    """The 36 raw cohort records, before any eigenmodes are computed."""
    return prepare_cohort()


@pytest.fixture
def small_cache(records, tmp_path):
    """Three real subjects at the first five frequencies: enough for quick fits."""
    subjects = [{**record, "empirical_meg": record["empirical_meg"][:, :5]} for record in records[:3]]
    return build_cache(tmp_path / "cache.pt", subjects, torch.linspace(2, 45, 40, dtype=torch.float64)[:5],
                       preprocessing_id="test_real_cohort_five_bins")


@pytest.fixture
def run_entry(small_cache, tmp_path):
    """A tiny LOOCV run on ``small_cache``, as ``load_experiment`` would return it."""
    path = tmp_path / "cache.pt"
    return {"id": "test/verification", "evaluation": "leave_one_subject_out",
            "cache_path": str(path), "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **loocv_settings()}
