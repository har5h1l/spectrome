"""Write the canonical run index from saved run records."""

import argparse
import csv
from pathlib import Path

from spectrome.filters import display_name, learned_options

from .loading import load_run_config, load_saved_object
from .reports import write_csv
from ..paths import RESULTS

START, END = "<!-- runs:start -->", "<!-- runs:end -->"
SIZES = {(32,): "small", (128,) * 3: "medium", (128,) * 5: "large"}


def select_runs(root=RESULTS, *, experiment=None):
    """Read completed run records from the index, optionally by experiment."""
    with (Path(root) / "runs.csv").open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream)
                if row["status"] == "complete" and (experiment is None or row["experiment"] == experiment)]


def run_row(root, run_dir):
    """One index row from a saved configuration and completed evaluation."""
    config = load_run_config(run_dir)
    run = run_dir.relative_to(root).as_posix()
    old_id = config.get("original", {}).get("old_id", "")
    row = {"run": run, "old_id": old_id, "experiment": run.split("/")[0],
           "status": config["status"], "cache_sha256": config["cache_sha256"]}
    if config["evaluation"] == "nested_cross_validation":
        summary = load_saved_object(run_dir / "results.pt")["outer_summary"]
        return {**row, "evaluation": "nested", "filter": "MLP (selected)",
                "graph_filter": "mlp", "local_filter": "analytical", "form": "free", "size": "",
                "hidden_sizes": "", "harmonics": 0, "local_harmonics": "",
                "tau_e_conditioned": False, "epochs": "", "learning_rate": "",
                "seed": config["protocol"]["training_seed"],
                "n_subjects": summary["n_subject_predictions"],
                "mean_analytical_r": summary["mean_analytical_r"],
                "mean_learned_r": summary["mean_selected_mlp_r"],
                "mean_gain_r": summary["mean_raw_r_difference"], "n_improved": ""}
    training = config["training_config"]
    filters = config["model_config"]["filters"]
    graph, local = filters["graph"], filters["local"]
    learned = learned_options(config["model_config"])
    widths = learned[0].get("hidden_sizes", [])
    with (run_dir / "tables/subject_scores.csv").open(newline="", encoding="utf-8") as stream:
        scores = list(csv.DictReader(stream))
    return {**row, "evaluation": "loocv", "filter": display_name(config["model_config"]),
            "graph_filter": graph["type"], "local_filter": local["type"],
            "form": learned[0].get("form", "free"),
            "size": SIZES.get(tuple(widths), ""), "hidden_sizes": str(widths) if widths else "",
            "harmonics": graph.get("harmonics", "" if graph["type"] == "analytical" else 0),
            "local_harmonics": (graph.get("harmonics", 0) if local["type"] == "shared"
                                else local.get("harmonics", "")),
            "tau_e_conditioned": any(item.get("tau_e_conditioned", False) for item in learned),
            "epochs": training["epochs"], "learning_rate": training["learning_rate"],
            "seed": training["seed"], "n_subjects": len(scores),
            "mean_analytical_r": config["mean_analytical_correlation"],
            "mean_learned_r": config["mean_learned_correlation"],
            "mean_gain_r": config["mean_correlation_difference"],
            "n_improved": sum(float(item["correlation_difference"]) > 0 for item in scores)}


def markdown_table(rows):
    lines = ["| Run | Filter | Layers | Epochs | LR | Mean r | Gain vs. analytical | Improved |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        improved = f"{row['n_improved']}/{row['n_subjects']}" if row["n_improved"] != "" else ""
        lines.append(f"| [`{row['run']}`]({row['run']}/summary.md) | {row['filter']} | "
                     f"{row['hidden_sizes']} | {row['epochs']} | {row['learning_rate']} | "
                     f"{row['mean_learned_r']:.6f} | {row['mean_gain_r']:+.6f} | {improved} |")
    return "\n".join(lines)


def write_index(root=RESULTS):
    root = Path(root)
    rows = [run_row(root, path.parent) for path in sorted(root.rglob("config.json"))
            if load_run_config(path.parent)["status"] == "complete"]
    write_csv(root / "runs.csv", rows)
    readme = root / "README.md"
    if readme.is_file():
        content = readme.read_text(encoding="utf-8")
        if START in content and END in content:
            head, rest = content.split(START, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{START}\n{markdown_table(rows)}\n{END}{tail}", encoding="utf-8")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    rows = write_index(args.results)
    print(f"{len(rows)} runs -> {args.results / 'runs.csv'}")


if __name__ == "__main__":
    main()
