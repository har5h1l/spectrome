"""Repository locations for configurations, results, and cohort caches."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
CONFIGS = REPO / "configs"
CACHES = RESULTS / "caches"
COHORT_CACHE = CACHES / "cohort.pt"


def repo_path(path):
    """Resolve a path given relative to the repository root (absolute paths pass through)."""
    path = Path(path)
    return path if path.is_absolute() else REPO / path


def repo_relative(path):
    """Return ``path`` relative to the repository when it lies inside it, else absolute."""
    path = Path(path).resolve()
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)
