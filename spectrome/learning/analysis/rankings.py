"""Generate a LOOCV ranking or a named comparison with the analytical filter.

Runs are named by their folder relative to ``results/`` (for example
``graph_mlp/sweep/h8_sigmoid_e100_lr1e-3``); the ``old_id`` column of ``results/runs.csv`` maps the old
``basic_mlp_N`` names. Fixed MLP runs and ``filters`` runs can be mixed.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from spectrome.filters import display_name, learned_options

from ..paths import REPO, RESULTS
from .loading import load_loocv_scores, load_run_config
from .index import select_runs
from .reports import write_csv
from .statistics import apply_bonferroni, paired_fisher_z_test

def _model_fields(model):
    learned = learned_options(model)[0]
    return {"filter": display_name(model), "hidden_sizes": json.dumps(learned.get("hidden_sizes", [])),
            "activation": learned.get("activation", ""), "omega_scale": learned.get("omega_scale", ""),
            "model_config": json.dumps(model, sort_keys=True)}


def _path_label(path):
    return str(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def _collect_scores(root, run_ids, reference_id):
    configs = {run_id: load_run_config(root / run_id) for run_id in run_ids}
    reference_config = configs[reference_id]
    reference_dir = root / reference_id
    reference = load_loocv_scores(reference_dir)
    ids = reference["provenance"]["subject_ids"]
    analytical = reference["analytical"]
    runs = []
    for run_id, config in configs.items():
        run_dir = root / run_id
        if config.get("status") != "complete":
            raise ValueError(f"{run_id}: expected a completed LOOCV run")
        if run_id == reference_id:
            scores = reference
        else:
            if config["cache_sha256"] != reference_config["cache_sha256"]:
                raise ValueError(f"{run_id}: canonical cache differs from {reference_id}")
            scores = load_loocv_scores(run_dir)
        if (set(scores["analytical"]) != set(ids) or set(scores["learned"]) != set(ids)
                or any(not math.isclose(scores["analytical"][key], analytical[key],
                                        rel_tol=1e-12, abs_tol=1e-12) for key in ids)):
            raise ValueError(f"{run_id}: subject IDs or analytical scores differ from {reference_id}")
        training = config["training_config"]
        learned = [scores["learned"][key] for key in ids]
        baseline = [analytical[key] for key in ids]
        gains = [left - right for left, right in zip(learned, baseline)]
        row = {
            "run_id": run_id, **_model_fields(config["model_config"]),
            **{key: training[key] for key in ("epochs", "learning_rate", "seed")},
            **{key: training.get(key) for key in ("optimizer", "device", "dtype")},
            "n_subjects": len(ids), "mean_r": mean(learned), "sd_r": stdev(learned),
            "analytical_mean_r": mean(baseline), "analytical_sd_r": stdev(baseline),
            "mean_gain_r": mean(gains), "sd_gain_r": stdev(gains),
            "n_improved": sum(gain > 0 for gain in gains), "run_dir": _path_label(run_dir),
        }
        source = {
            "run_id": run_id, "run_dir": row["run_dir"],
            "config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest(),
            "cache_sha256": config["cache_sha256"],
            "forward_sha256": scores["provenance"]["forward_sha256"],
            "scores_sha256": hashlib.sha256(
                json.dumps([scores["learned"], scores["analytical"]], sort_keys=True).encode()
            ).hexdigest(),
        }
        runs.append((row, scores["learned"], source))
    return sorted(runs, key=lambda run: (-run[0]["mean_gain_r"], run[0]["run_id"])), analytical, ids


def _snapshot_files(directory, snapshot_id, runs, analytical, ids, reference_id):
    contrasts = [f"{row['run_id']}_vs_analytical" for row, _, _ in runs]
    tests = [
        paired_fisher_z_test(
            learned, analytical, left_label=row["run_id"], right_label="analytical",
            contrast=contrast, expected_subject_ids=ids,
        )
        for (row, learned, _), contrast in zip(runs, contrasts)
    ]
    family = apply_bonferroni(tests, family_name=snapshot_id, planned_contrasts=contrasts)
    rows = []
    for (row, _, _), comparison in zip(runs, family["comparisons"]):
        interval = comparison["fisher_z_difference_95_percent_ci"] or {}
        rows.append({
            **row, "contrast": comparison["contrast"],
            "mean_difference_z": comparison["fisher_z_difference_mean"],
            "sd_difference_z": comparison["fisher_z_difference_sd"],
            "ci95_low_z": interval.get("low"), "ci95_high_z": interval.get("high"),
            "t_statistic": comparison["t_statistic"],
            "degrees_of_freedom": comparison["degrees_of_freedom"],
            "p_raw": comparison["p_value_unadjusted"],
            "p_bonferroni": comparison["adjustment"]["p_value"],
            "family_size": family["planned_tests"], "test_status": comparison["status"],
        })
    manifest = {
        "snapshot_id": snapshot_id,
        "run_ids": [row["run_id"] for row in rows],
        "family_size": family["planned_tests"], "alpha": family["alpha"],
        "correction": family["method"], "method": tests[0]["method"],
        "confidence_intervals": "Unadjusted 95% Fisher-z intervals",
        "scope": "Exploratory fixed-configuration LOOCV on a reused cohort",
        "reference_run_id": reference_id, "subject_ids": ids,
        "inputs": [source for _, _, source in runs],
    }
    write_csv(directory / "comparisons.csv", rows)
    (directory / "family.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", choices=("ranking", "snapshot"))
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--experiment")
    parser.add_argument("--reference-run")
    parser.add_argument("--snapshot-id")
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="Root that run IDs are relative to")
    parser.add_argument("--output", type=Path, default=RESULTS / "analysis/loocv-vs-analytical")
    args = parser.parse_args(argv)
    available = {row["run"] for row in select_runs(args.results, experiment=args.experiment)
                 if row["evaluation"] == "loocv"}
    if args.report == "snapshot" and not args.run_ids:
        parser.error("snapshot requires an explicit comparison family in --run-ids")
    args.run_ids = args.run_ids or sorted(available)
    if not args.run_ids or len(set(args.run_ids)) != len(args.run_ids) or not set(args.run_ids) <= available:
        parser.error("provide unique completed LOOCV IDs from runs.csv")
    args.reference_run = args.reference_run or args.run_ids[0]
    if args.reference_run not in args.run_ids:
        parser.error("--reference-run must be selected")
    if args.report == "snapshot":
        name = args.snapshot_id
        if not name or Path(name).name != name or name in {".", ".."}:
            parser.error("snapshot requires a single folder name via --snapshot-id")
        destination = args.output / "snapshots" / name
    else:
        if args.snapshot_id is not None:
            parser.error("--snapshot-id applies only to snapshot")
        destination = args.output

    runs, analytical, ids = _collect_scores(args.results.resolve(), args.run_ids, args.reference_run)
    parent = destination.parent if args.report == "snapshot" else destination
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        if args.report == "ranking":
            write_csv(stage / "ranking.csv", [row for row, _, _ in runs]).replace(destination / "ranking.csv")
        else:
            _snapshot_files(stage, name, runs, analytical, ids, args.reference_run)
            if destination.exists():
                if any((destination / path.name).read_bytes() != path.read_bytes() for path in stage.iterdir()):
                    raise ValueError(f"{destination}: snapshot differs; use a new --snapshot-id")
            else:
                stage.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
