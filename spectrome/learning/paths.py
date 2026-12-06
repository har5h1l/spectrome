"""Repository locations and the rule for finding a run's cohort cache.

Runs live under ``results/<family>/...`` (see ``results/README.md``). A run
that used a shared cache records ``cache_path`` relative to the repository
(``results/caches/cohort_v2.pt``); a run that prepared its own cache records
it relative to the run folder (``cache/cohort.pt``). The recorded sha256 is
checked wherever a cache is loaded, so either form is safe.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
CONFIGS = REPO / "configs"


def repo_path(path):
    """Resolve a path given relative to the repository root (absolute paths pass through)."""
    path = Path(path)
    return path if path.is_absolute() else REPO / path


def repo_relative(path):
    """Return ``path`` relative to the repository when it lies inside it, else absolute."""
    path = Path(path).resolve()
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)


def resolve_cache_path(run_dir, cache_path):
    """Find a run's cache: absolute, then run-relative, then repository-relative."""
    path = Path(cache_path)
    if path.is_absolute():
        return path
    local = Path(run_dir) / path
    return local if local.is_file() else REPO / path
