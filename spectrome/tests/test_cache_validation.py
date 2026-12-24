"""The cohort cache validator rejects inputs whose parts do not line up."""

import pytest

torch = pytest.importorskip("torch")

from spectrome.learning.data import check_cache
from spectrome.tests.conftest import FIXTURE_CACHE


@pytest.mark.parametrize("damage, message", [
    ("old_format", "version 2"),
    ("omega", "omega must match"),
    ("graph_frequency", "graph frequency differs"),
    ("duplicate_id", "unique nonempty"),
    ("observed_regions", "outside the connectome"),
    ("nonfinite_graph", "nonfinite"),
])
def test_cache_rejects_inconsistent_inputs(damage, message):
    cache = torch.load(FIXTURE_CACHE, weights_only=True)
    if damage == "old_format":
        cache["format_version"] = 1
    elif damage == "omega":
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
        check_cache(cache)
