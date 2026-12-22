"""Run the ordered entries of a named experiment."""

import argparse
import json
from pathlib import Path
import time

from .analysis import analyze_run
from .paths import RESULTS
from .training.experiments import load_experiment, validate_launch, verify_completed
from .training.loocv import run_loocv
from .training.nested_cv import nested_cross_validate
from .training.records import (
    initialize_run, prepare_run_cache, record_run_complete, record_run_failure,
    record_training_complete, run_log,
)


def run_experiment(run_dir, entry):
    """Fit a fresh run against its pinned cache and verify before completion."""
    run_dir = Path(run_dir)
    validate_launch(entry)  # an invalid entry must not leave a folder behind
    config = initialize_run(run_dir, entry)
    with run_log(run_dir):
        try:
            cache = prepare_run_cache(run_dir, config)
            print(f"Prepared {config['n_subjects']} subjects in {run_dir}", flush=True)
            started = time.perf_counter()
            if entry["evaluation"] == "nested_cross_validation":
                protocol = entry["protocol"]
                results = nested_cross_validate(
                    cache, run_dir, protocol, source_sha256=config["source_sha256"],
                    cache_sha256=config["cache_sha256"],
                    candidate_execution_order=protocol.get("candidate_execution_order"),
                )
            else:
                results = run_loocv(
                    cache, run_dir, model_config=entry["model_config"],
                    training_config=entry["training_config"], cache_sha256=config["cache_sha256"],
                )
            record_training_complete(run_dir, config, started)
            started = time.perf_counter()
            analyze_run(run_dir)
            record_run_complete(run_dir, config, started, results)
            print(f"Complete: {run_dir}", flush=True)
        except Exception as error:
            record_run_failure(run_dir, config, error)
            raise
    return run_dir


def run_experiments(entries, *, root=RESULTS):
    """Check existing folders before starting any missing runs, in declared order."""
    root = Path(root).resolve()
    pending = []
    directories = []
    for entry in entries:
        directory = root / entry["id"]
        if not directory.resolve().is_relative_to(root):
            raise ValueError(f"Run directory escapes results: {directory}")
        if entry["completed"] or directory.exists():
            verify_completed(entry, root)
            print(f"Skipping completed run: {entry['id']}", flush=True)
        else:
            pending.append((directory, entry))
        directories.append(directory)
    for directory, entry in pending:
        run_experiment(directory, entry)
    return directories


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--only", help="Include runs whose experiment-relative IDs start with this prefix")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    entries = load_experiment(args.experiment, only=args.only)
    if args.dry_run:
        print(json.dumps(entries, indent=2))
    else:
        return run_experiments(entries)


if __name__ == "__main__":
    main()
