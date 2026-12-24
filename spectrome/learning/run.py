"""Train the missing runs of an experiment, then rebuild its tables and figures."""

import argparse
import json
from pathlib import Path
import time

from .analysis.report import report_experiment
from .experiments import is_complete, load_experiment, validate_run
from .nested_cv import nested_cross_validate
from .records import RESULTS, create_run, fail_run, finish_run, run_log
from .training import run_loocv


def run_experiment(name, only="", report_only=False):
    """Train every declared run that has no results folder, then report all of them.

    All existing folders are checked before anything is trained. With
    ``report_only``, a missing run is an error.
    """
    entries = load_experiment(name, only)
    missing = [entry for entry in entries if not is_complete(entry, RESULTS / entry["id"])]
    if missing and report_only:
        raise SystemExit("--report-only never trains, but these runs have no results: "
                         + ", ".join(entry["id"] for entry in missing))
    for entry in missing:
        run_one(entry)
    report_experiment(name, [entry["id"] for entry in entries])


def run_one(entry, results=RESULTS):
    """Train one run in a new folder and verify that its weights replay."""
    validate_run(entry)
    run_dir = Path(results) / entry["id"]
    config, cache = create_run(run_dir, entry)
    with run_log(run_dir):
        try:
            print(f"Training {entry['id']} on {config['n_subjects']} subjects", flush=True)
            started = time.perf_counter()
            if entry["evaluation"] == "nested_cross_validation":
                nested_cross_validate(cache, run_dir, entry["protocol"], config["source_sha256"])
            else:
                run_loocv(cache, run_dir, entry["model_config"], entry["training_config"])
            finish_run(run_dir, config, time.perf_counter() - started)
            print(f"Complete: {run_dir}", flush=True)
        except Exception as error:
            fail_run(run_dir, config, error)
            raise
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="the name of a file in configs/, without .toml")
    parser.add_argument("--only", default="", help="use only the runs whose ID starts with this prefix")
    parser.add_argument("--report-only", action="store_true", help="rebuild the reports; never train")
    parser.add_argument("--dry-run", action="store_true", help="check and print the runs, then stop")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(load_experiment(args.experiment, args.only), indent=2))
    else:
        run_experiment(args.experiment, args.only, args.report_only)


if __name__ == "__main__":
    main()
