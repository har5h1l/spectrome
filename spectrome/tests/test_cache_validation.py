"""The cohort cache validator rejects inputs whose parts do not line up."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from spectrome.learning.data.helpers import validate_training_cache

FIXTURE = Path(__file__).with_name("fixtures") / "mlp_reference_cache.pt"


@pytest.mark.parametrize("damage, message", [
    ("omega", "omega must match"),
    ("graph_frequency", "graph frequency differs"),
    ("duplicate_id", "unique nonempty"),
    ("observed_regions", "outside the connectome"),
    ("nonfinite_graph", "nonfinite"),
])
def test_cache_rejects_inconsistent_inputs(damage, message):
    cache = torch.load(FIXTURE, weights_only=True)
    if damage == "omega":
        cache["omega"] *= 2
    elif damage == "graph_frequency":
        cache["subjects"][0]["graphs"][0]["w"] += 1
    elif damage == "duplicate_id":
        cache["subjects"][1]["subject_id"] = cache["subjects"][0]["subject_id"]
    elif damage == "observed_regions":
        cache["subjects"][0]["observed_regions"][0] = 999
    else:
        cache["subjects"][0]["graphs"][0]["eigenvectors"][0, 0] = float("nan")
    with pytest.raises(ValueError, match=message):
        validate_training_cache(cache)
