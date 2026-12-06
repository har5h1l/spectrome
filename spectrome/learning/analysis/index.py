"""Write the run index: ``results/runs.csv`` and the run table in ``results/README.md``.

Run with ``python -m spectrome.learning.analysis.index``. Reads only saved
``config.json`` records, subject score tables and nested results; it trains
and replays nothing. Old IDs (``basic_mlp_N``,
``filter_ladder_*``) are carried over from the existing ``runs.csv``; a new
run gets an empty old ID.
The README table sits between the ``runs:start`` and ``runs:end`` markers.
"""

import argparse
import csv
import json
import re
from pathlib import Path

from spectrome.filters import display_name

from ..paths import RESULTS
from .reports import write_csv

START, END = "<!-- runs:start -->", "<!-- runs:end -->"
# Table order: run groups as a reader meets them, then old run number, then learning rate.
GROUP_ORDER = ("mlp/sweep", "mlp/tau_e", "mlp", "gamma/cohort_tau", "gamma/cohort_tau_gain",
               "gamma/generalized", "per_bin")


def _run_dirs(root):
    return sorted(path.parent for path in root.rglob("config.json")
                  if "caches" not in path.relative_to(root).parts
                  and "analysis" not in path.relative_to(root).parts)


def _row_order(row):
    group = row["run"].rsplit("/", 1)[0] if "/" in row["run"] else ""
    rank = GROUP_ORDER.index(group) if group in GROUP_ORDER else len(GROUP_ORDER)
    number = re.match(r"basic_mlp_(\d+)", row["old_id"])
    rate = row["learning_rate"] if row["learning_rate"] != "" else 0.0
    return (rank, group, int(number.group(1)) if number else -1, rate, row["run"])


def _improved(run_dir):
    table = run_dir / "tables/subject_scores.csv"
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return sum(float(row["correlation_difference"]) > 0 for row in rows), len(rows)


def run_row(root, run_dir, old_ids):
    """One index row from a run's saved records."""
    config = json.loads((run_dir / "config.json").read_text())
    run = run_dir.relative_to(root).as_posix()
    row = {"run": run, "old_id": old_ids.get(run, ""), "family": run.split("/")[0],
           "status": config.get("status"), "cache": Path(config["cache_path"]).name}
    if config.get("evaluation") == "nested_cross_validation":
        summary = json.loads((run_dir / config["results_path"]).read_text())["outer_summary"]
        return {**row, "evaluation": "nested", "filter": "MLP (selected)", "epochs": "",
                "learning_rate": "", "seed": config["protocol"]["training_seed"],
                "n_subjects": summary["n_subject_predictions"],
                "mean_analytical_r": summary["mean_analytical_r"],
                "mean_learned_r": summary["mean_selected_mlp_r"],
                "mean_gain_r": summary["mean_raw_r_difference"], "n_improved": ""}
    training = config["training_config"]
    improved, n_subjects = _improved(run_dir)
    return {**row, "evaluation": "loocv", "filter": display_name(config["model_config"]),
            "epochs": training["epochs"], "learning_rate": training["learning_rate"],
            "seed": training["seed"], "n_subjects": n_subjects,
            "mean_analytical_r": config["mean_analytical_correlation"],
            "mean_learned_r": config["mean_learned_correlation"],
            "mean_gain_r": config["mean_correlation_difference"], "n_improved": improved}


def _architecture(root, row):
    if row["evaluation"] == "nested":
        return "six candidates"
    model = json.loads((root / row["run"] / "config.json").read_text())["model_config"]
    if "filters" in model:
        return ""
    tau = " + τe input" if model.get("tau_e_conditioned") else ""
    return f"{model['hidden_sizes']} {model.get('activation') or 'tanh'}{tau}"


def markdown_table(root, rows):
    lines = ["| Run | Old ID | Filter | Layers | Epochs | LR | Mean r | Gain vs. analytical | Improved |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        improved = f"{row['n_improved']}/{row['n_subjects']}" if row["n_improved"] != "" else ""
        lines.append(f"| `{row['run']}` | {row['old_id']} | {row['filter']} | "
                     f"{_architecture(root, row)} | {row['epochs']} | {row['learning_rate']} | "
                     f"{row['mean_learned_r']:.6f} | {row['mean_gain_r']:+.6f} | {improved} |")
    return "\n".join(lines)


def write_index(root=RESULTS):
    root = Path(root)
    old_ids = {}
    index_path = root / "runs.csv"
    if index_path.is_file():
        with index_path.open(newline="", encoding="utf-8") as stream:
            old_ids = {row["run"]: row["old_id"] for row in csv.DictReader(stream)}
    rows = sorted((run_row(root, run_dir, old_ids) for run_dir in _run_dirs(root)), key=_row_order)
    write_csv(root / "runs.csv", rows)
    readme = root / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{START}\n{markdown_table(root, rows)}\n{END}{tail}",
                              encoding="utf-8")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    rows = write_index(args.results)
    print(f"{len(rows)} runs -> {args.results / 'runs.csv'}")


if __name__ == "__main__":
    main()
