"""Write the tables, figures and summaries of runs, comparisons and experiments.

Everything here is rebuilt from ``results.pt``, ``weights.pt`` and the cohort
cache. No report changes a saved run.
"""

import csv
import json
from pathlib import Path

import numpy as np

from spectrome.filters import display_name, learned_options

from ..data import load_cache
from ..experiments import load_comparisons, load_experiment, read_catalog
from ..nested_cv import load_nested_run
from ..records import REPO, RESULTS, load_config, load_run
from . import figures, metrics

RUN_FIGURES = {
    "held_out_scores": "Scores of each subject, and gains over the analytical model from smallest to largest.",
    "spectra_across_subjects": "Regions are averaged within each subject; bands are one SD over subjects.",
    "learned_filters": "Filters used for the held-out subjects.",
    "spectra_by_region": "Share of 1 − r at each region and frequency, averaged over subjects.",
    "training_curves": "Loss of each fold as a running median over 1% of the epochs, which hides brief spikes. Dots show the "
                       "loss of the final weights.",
}
COMPARISON_FIGURES = {
    "scores": "Each point is one subject.",
    "misfit": "Learned minus analytical share of 1 − r; below 0 is better. Greek letters mark the bands.",
    "spectra": "Mean over regions and subjects of the normalized spectra that the loss compares.",
    "filters": "Mean magnitude (log scale), and phase in radians of the mean filter, over the held-out subjects. "
               "Each phase curve is shifted by whole turns (2π) to lie closest to the analytical one.",
}


def report_experiment(name, run_ids=None, results=RESULTS):
    """Rebuild every report of an experiment from its saved runs.

    ``run_ids`` limits the per-run reports. The ranking and the comparisons
    always use all saved runs. A comparison with a missing run is skipped.
    """
    catalog = read_catalog(name)
    cache = load_cache(REPO / catalog["cache"], catalog["cache_sha256"])
    analyses = {}

    def get(run_id):
        if run_id not in analyses:
            analyses[run_id] = analyse(load_any_run(results / run_id, cache))
        return analyses[run_id]

    declared = [entry["id"] for entry in load_experiment(name)]
    for run_id in declared if run_ids is None else run_ids:
        print(f"Reporting {run_id}", flush=True)
        analyses[run_id] = report_run(results / run_id, cache)

    output = results / "analysis" / name
    saved = [get(run_id) for run_id in declared if (results / run_id).exists()]
    write_csv(output / "ranking.csv", ranking_rows(saved), digits=10)
    for comparison in load_comparisons(name):
        missing = [run_id for row in comparison["rows"] for run_id in row["runs"]
                   if not (results / run_id).exists()]
        if missing:
            print(f"Skipping comparison {comparison['id']}; missing runs: {', '.join(missing)}", flush=True)
            continue
        print(f"Comparing {comparison['id']}", flush=True)
        report_comparison(comparison, get, output / comparison["id"])
    if "reference_curves" in catalog:
        report_reference_curves(get(catalog["reference_curves"]["run"]), results / "analysis" / "reference_curves")
    write_index(results)


def load_any_run(run_dir, cache=None):
    nested = load_config(run_dir)["evaluation"] == "nested_cross_validation"
    return load_nested_run(run_dir, cache) if nested else load_run(run_dir, cache)


# One run


def report_run(run_dir, cache=None):
    """Replay a run, then write its tables, figures and summary."""
    run_dir = Path(run_dir)
    run = load_any_run(run_dir, cache)
    analysis = analyse(run)
    nested = run["config"]["evaluation"] == "nested_cross_validation"
    tables = nested_tables(run) if nested else loocv_tables(run, analysis)
    for name, rows in tables.items():
        write_csv(run_dir / "tables" / f"{name}.csv", rows)
    for name in RUN_FIGURES:
        figures.save_figure(getattr(figures, name)(analysis), run_dir / "figures/summary" / f"{name}.png")
    (run_dir / "summary.md").write_text(run_summary(run, analysis, tables), encoding="utf-8")
    return analysis


def analyse(run):
    """Calculate everything that the tables and figures of one run need."""
    shapes = metrics.spectral_shapes(run)
    regional = metrics.region_scores(shapes)
    config = run["config"]
    nested = config["evaluation"] == "nested_cross_validation"
    filters = {slot: metrics.filter_values(run, slot) for slot in ("graph", "local")}
    filters = {slot: values for slot, values in filters.items() if values is not None}
    return {
        "id": run["id"], "config": config,
        "name": "nested CV, selected MLP" if nested else display_name(config["model_config"]),
        "hz": run["frequencies_hz"].numpy(),
        "regional": regional, "scores": metrics.subject_scores(run, regional),
        "training_gain": metrics.training_gain(run),
        "loss_rise": metrics.loss_rise(run["folds"]), "jumps": metrics.jump_folds(run),
        "losses": [metrics.smoothed_loss(fold["history"]) for fold in run["folds"]],
        "final_losses": [fold["final_loss"] for fold in run["folds"]],
        "shapes": shapes, "curves": {key: values.mean(dim=1).numpy() for key, values in shapes.items()},
        "misfit": metrics.frequency_misfit(shapes), "region_misfit": metrics.region_misfit(shapes),
        "filters": filters,
        "energy": {slot: metrics.energy_above_cap(run, slot) for slot in filters},
    }


def loocv_tables(run, analysis):
    """Build the subject, region, loss and filter tables of one LOOCV run."""
    subject_rows, region_rows, history_rows, filter_rows, dense_rows = [], [], [], [], []
    order = list(run["subjects"])
    for fold in run["results"]["folds"]:
        subject_id = fold["held_out_subject_id"]
        subject, index = run["subjects"][subject_id], order.index(subject_id)
        base = {"fold": fold["fold"], "subject_id": subject_id}
        analytical, learned = (analysis["regional"][model][index] for model in ("analytical", "learned"))
        subject_rows.append({
            **base, "n_training_subjects": len(fold["training_subject_ids"]), "n_regions": len(learned),
            # The first runs did not save training scores.
            "analytical_training_correlation": fold.get("analytical_training_correlation", ""),
            "learned_training_correlation": fold.get("learned_training_correlation", ""),
            **score_columns(analytical.mean(), learned.mean())})
        region_rows.extend({**base, "meg_region_row": row, "model_node_index": node,
                            **score_columns(analytical[row], learned[row])}
                           for row, node in enumerate(subject["observed_regions"].tolist()))
        history_rows.extend({**base, **step} for step in fold["history"])
        for slot in ("graph", "local"):
            if fold[f"Fe_{slot}"] is not None:
                filter_rows.extend(filter_rows_for({**base, "slot": slot}, subject, run["frequencies_hz"],
                                                   fold[f"Fe_{slot}"]))
        dense_rows.extend(dense_filter_rows(run, fold, {"fold": fold["fold"]}))
    tables = {"subject_scores": subject_rows, "region_scores": region_rows,
              "training_history": history_rows, "filter_values": filter_rows}
    return {**tables, "dense_filter_values": dense_rows} if dense_rows else tables


def nested_tables(run):
    """Build the outer scores, selection evidence, loss and filter tables of a nested run."""
    candidates = run["results"]["candidates"]
    outer_rows, candidate_rows, inner_rows, history_rows, inner_history, dense_rows = [], [], [], [], [], []
    for outer in run["results"]["outer_folds"]:
        base = {"outer_fold": outer["outer_fold"]}
        outer_rows.extend({
            **base, "subject_id": row["subject_id"], "selected_candidate_id": row["selected_candidate_id"],
            "n_regions": len(run["subjects"][row["subject_id"]]["observed_regions"]),
            "analytical_r": row["analytical_r"], "selected_mlp_r": row["learned_r"],
            "raw_r_difference": row["raw_r_difference"],
        } for row in outer["outer_subject_records"])
        inner_fold = {subject_id: inner["inner_fold"] for inner in outer["inner_splits"]
                      for subject_id in inner["validation_subject_ids"]}
        for candidate in candidates:
            candidate_id = candidate["candidate_id"]
            selected = candidate_id == outer["selected_candidate_id"]
            candidate_rows.append({
                **base, "candidate_id": candidate_id, "selected": selected,
                "mean_inner_raw_r": outer["candidate_mean_raw_r"][candidate_id],
                "model_config": json.dumps(candidate["model_config"], sort_keys=True),
                "training_config": json.dumps(candidate["training_config"], sort_keys=True)})
            inner_rows.extend({
                **base, "inner_fold": inner_fold[row["subject_id"]], "candidate_id": candidate_id,
                "subject_id": row["subject_id"], "validation_r": row["r"], "selected": selected,
            } for row in outer["candidate_scores"][candidate_id])
        history_rows.extend({**base, **step} for step in outer["outer_refit"]["training_history"])
        inner_history.extend({**base, "candidate_id": fit["candidate_id"], "inner_fold": fit["inner_fold"], **step}
                             for fit in outer["inner_training_history"] for step in fit["history"])
        dense_rows.extend(dense_filter_rows(run, outer, base))
    tables = {"outer_subject_scores": outer_rows, "candidate_selection": candidate_rows,
              "inner_subject_scores": inner_rows, "training_history": history_rows,
              "inner_training_history": inner_history}
    return {**tables, "dense_filter_values": dense_rows} if dense_rows else tables


def score_columns(analytical, learned):
    return {"analytical_correlation": analytical.item(), "learned_correlation": learned.item(),
            "correlation_difference": (learned - analytical).item()}


def filter_rows_for(base, subject, frequencies_hz, learned):
    """List a complex filter next to the subject's analytical kernel, one row per frequency."""
    columns = {"frequency_hz": frequencies_hz.tolist()}
    for model, values in (("analytical", metrics.analytical_filter(subject, frequencies_hz)), ("learned", learned)):
        for part, numbers in (("real", values.real), ("imaginary", values.imag),
                              ("magnitude", values.abs()), ("phase_rad", values.angle())):
            columns[f"{model}_{part}"] = numbers.tolist()
    return [{**base, **dict(zip(columns, numbers))} for numbers in zip(*columns.values())]


def dense_filter_rows(run, fold, base):
    dense = fold.get("dense_filter") or {}
    return [row for slot in ("graph", "local") for subject_id, values in dense.get(f"Fe_{slot}", {}).items()
            for row in filter_rows_for({**base, "subject_id": subject_id, "slot": slot},
                                       run["subjects"][subject_id], dense["frequencies_hz"], values)]


def run_summary(run, analysis, tables):
    """Describe one run: settings, held-out scores, figures and tables."""
    config, scores = run["config"], analysis["scores"]
    gain = metrics.paired_difference(scores["learned"], scores["analytical"])
    measures = [
        ["Mean analytical r", f"{scores['analytical'].mean():.6f}"],
        ["Mean learned r", f"{scores['learned'].mean():.6f}"],
        ["Mean gain", f"{gain['mean']:+.6f}"], ["Median gain", f"{gain['median']:+.6f}"],
        ["Subjects improved", f"{gain['n_higher']}/{gain['n']}"],
        ["Folds that end more than 1% above their lowest loss",
         f"{(analysis['loss_rise'] > metrics.JUMP).sum()}/{len(analysis['loss_rise'])}"]]
    if analysis["training_gain"] is not None:
        measures.append(["Mean training gain", f"{analysis['training_gain']:+.6f}"])
    settings = nested_protocol_summary(run) if "protocol" in config else [
        f"Leave-one-subject-out over {gain['n']} subjects. {config['training_config']['epochs']} epochs, "
        f"Adam learning rate {config['training_config']['learning_rate']}, seed {config['training_config']['seed']}.",
        "", f"Model settings: `{json.dumps(config['model_config'], sort_keys=True)}`."]
    return "\n".join([
        f"# {config['id']}", "", f"Filter: {analysis['name']}.", "", *settings, "",
        *markdown_table(["Held-out measure", "Value"], measures), "",
        "Each score is the mean spectral correlation over the subject's regions. The seven fitted SGM "
        "parameters come from the same MEG data and stay fixed. Scores describe spectral shape, not power.", "",
        *(line for name, caption in RUN_FIGURES.items()
          for line in (f"![{name}](figures/summary/{name}.png)", "", caption, "")),
        "Tables: " + ", ".join(f"[{name}](tables/{name}.csv)" for name in tables) + ". "
        "Settings and provenance: [config.json](config.json).", ""])


def nested_protocol_summary(run):
    """Describe the protocol, how often each candidate won and the declared test."""
    results, protocol = run["results"], run["config"]["protocol"]
    counts = results["outer_summary"]["selected_candidate_counts"]
    lines = [
        f"Nested cross-validation: {len(results['outer_folds'])} outer folds with {protocol['inner_folds']} inner "
        "folds each. Inner validation scores choose the candidate; the outer subjects are predicted once, after "
        "refitting. Earlier runs on this cohort informed the candidate list, so the cohort is not untouched.", "",
        *markdown_table(["Candidate", "Held-out subjects predicted with it"],
                        [[f"`{candidate_id}`", count] for candidate_id, count in counts.items()])]
    for test in results["statistics"]:
        lines += ["", f"Declared test, {test['contrast']}: paired Fisher z, n = {test['n_subject_pairs']}, "
                  f"t({test['degrees_of_freedom']}) = {test['t_statistic']:.4f}, unadjusted "
                  f"p = {test['p_value_unadjusted']:.3g}. Exploratory, because outer training sets overlap."]
    return lines


# Comparisons


def report_comparison(comparison, get, output):
    """Write one comparison's tables, figures and report. ``get`` returns a run's analysis."""
    labels = comparison["labels"]
    panels = [(row["name"], {label: get(run_id) for label, run_id in zip(labels, row["runs"])})
              for row in comparison["rows"]]
    baselines = [analysis["scores"]["analytical"] for _, runs in panels for analysis in runs.values()]
    if not np.allclose(baselines, baselines[0], atol=1e-10, rtol=0):
        raise ValueError(f"{comparison['id']}: the runs have different analytical scores or subjects")

    scores = [{"row": name, "label": label, **score_row(analysis)}
              for name, runs in panels for label, analysis in runs.items()]
    paired = [row for name, runs in panels for row in paired_rows(name, runs)]
    misfit = [{"row": name, "label": label, "run": analysis["id"], **band}
              for name, runs in panels for label, analysis in runs.items()
              for band in metrics.band_misfit(analysis["misfit"], analysis["hz"])]
    for name, rows in (("scores", scores), ("paired", paired), ("misfit", misfit)):
        write_csv(output / f"{name}.csv", rows, digits=6)
    for name in COMPARISON_FIGURES:
        figures.save_figure(getattr(figures, f"comparison_{name}")(panels), output / f"{name}.png")
    (output / "report.md").write_text(comparison_report(comparison, scores, paired, misfit), encoding="utf-8")


def score_row(analysis):
    """Summarize one run's held-out gain, training gain and late loss jumps."""
    learned, analytical = analysis["scores"]["learned"], analysis["scores"]["analytical"]
    gain = metrics.paired_difference(learned, analytical)
    settled = metrics.paired_difference(learned, analytical, ~analysis["jumps"])
    row = {
        "run": analysis["id"], "mean_r": learned.mean(), "sd_r": learned.std(ddof=1),
        "mean_gain": gain["mean"], "median_gain": gain["median"], "sd_gain": gain["sd"],
        "n_improved": gain["n_higher"], "n_subjects": gain["n"], "training_gain": analysis["training_gain"],
        "n_jump_folds": int(analysis["jumps"].sum()), "mean_gain_without_jump_folds": settled["mean"],
        "largest_loss_rise": analysis["loss_rise"].max(),
    }
    for slot in ("graph", "local"):
        energy = analysis["energy"].get(slot, {"learned": None, "change": None})
        for name in ("learned", "change"):
            row[f"{slot}_{name}_energy_above_k8"] = None if energy[name] is None else energy[name].mean()
    return row


def paired_rows(name, runs):
    """Compare the first run of a row with each other one, with and without jump folds."""
    (first_label, first), *others = runs.items()
    rows = []
    for label, other in others:
        settled = ~(first["jumps"] | other["jumps"])
        for subjects, keep in (("all", None), ("without jump folds", settled)):
            rows.append({"row": name, "difference": f"{first_label} − {label}", "subjects": subjects,
                         **metrics.paired_difference(first["scores"]["learned"], other["scores"]["learned"], keep)})
    return rows


def comparison_report(comparison, scores, paired, misfit):
    bands = list(dict.fromkeys(row["band"] for row in misfit))
    band_rows = {(row["row"], row["label"], row["band"]): row for row in misfit}
    baseline = scores[0]["mean_r"] - scores[0]["mean_gain"]
    return "\n".join([
        f"# {comparison['question']}", "",
        "Generated by `python -m spectrome.learning.run <experiment> --report-only`. Do not edit.", "",
        f"**Gain** is mean held-out r minus the analytical {baseline:.6f}. **Training gain** is the same difference "
        "on the training subjects, averaged over folds. A **jump fold** ends with a training loss more than 1% above "
        "its lowest loss. No significance test was run.", "", "## Scores", "",
        *markdown_table(
            ["", "Run", "Mean r", "Gain", "Median gain", "Improved", "Training gain", "Jump folds",
             "Gain without jump folds"],
            [[row["row"], f"[{row['label']}](../../../{row['run']}/summary.md)", f"{row['mean_r']:.4f}",
              f"{row['mean_gain']:+.4f}", f"{row['median_gain']:+.4f}", f"{row['n_improved']}/{row['n_subjects']}",
              "" if row["training_gain"] is None else f"{row['training_gain']:+.4f}", row["n_jump_folds"],
              f"{row['mean_gain_without_jump_folds']:+.4f}"] for row in scores]),
        "", "![Gain by subject](scores.png)", "", COMPARISON_FIGURES["scores"], "", "## Paired differences", "",
        *markdown_table(
            ["", "Difference in r", "Subjects", "n", "Mean", "Median", "First is higher"],
            [[row["row"], row["difference"], row["subjects"], row["n"], f"{row['mean']:+.4f}",
              f"{row['median']:+.4f}", f"{row['n_higher']}/{row['n']}"] for row in paired]),
        "", "## Misfit by frequency", "",
        "Change in 1 − r from the analytical model, × 1000, with the number of subjects that improve. Negative is "
        "better. The last column leaves out the two end bins, where the smoothing pads with zeros.", "",
        *markdown_table(
            ["", "Run", *(band[0].upper() + band[1:] for band in bands)],
            [[row["row"], row["label"], *(
                f"{1000 * item['change']:+.2f} ({item['n_improved']})"
                for item in (band_rows[row["row"], row["label"], band] for band in bands))] for row in scores]),
        "", *(line for name in ("misfit", "spectra", "filters")
              for line in (f"![{name}]({name}.png)", "", COMPARISON_FIGURES[name], "")),
        "Tables: [scores](scores.csv), [paired](paired.csv), [misfit](misfit.csv).", ""])


def ranking_rows(analyses):
    """List the runs of an experiment from the largest mean gain to the smallest."""
    rows = [{"run": analysis["id"], "filter": analysis["name"], **score_row(analysis)} for analysis in analyses]
    return sorted(rows, key=lambda row: (-row["mean_gain"], row["run"]))


def report_reference_curves(analysis, output):
    """Compare one run with simple curves that use no model."""
    rows = metrics.reference_curves(analysis["shapes"], analysis["hz"])
    write_csv(output / "reference_curves.csv", rows, digits=6)
    (output / "report.md").write_text("\n".join([
        "# How far are the models from simple reference curves?", "",
        "Generated by `python -m spectrome.learning.run <experiment> --report-only`. Do not edit.", "",
        f"**Learned** is [`{analysis['id']}`](../../{analysis['id']}/summary.md). **Mean of the other subjects** uses "
        "the measured spectra of the other subjects, so it is a held-out prediction. **Regional pattern r** "
        "correlates how the regions differ from the subject's mean curve in the prediction and in the data.", "",
        *markdown_table(
            ["Prediction", "Mean r", "Misfit above 25 Hz", "Better than analytical", "Regional pattern r"],
            [[row["curve"], f"{row['mean_r']:.4f}", f"{row['misfit_above_25hz']:.4f}",
              f"{row['n_better_than_analytical']}/{row['n_subjects']}",
              "one curve" if row["regional_pattern_r"] is None else f"{row['regional_pattern_r']:.3f}"] for row in rows]),
        "", "Table: [reference_curves](reference_curves.csv).", ""]), encoding="utf-8")


# Run index


def write_index(results=RESULTS):
    """Rewrite ``runs.csv`` and the run table in the results README from the saved runs."""
    results = Path(results)
    rows = [index_row(results, path.parent) for path in sorted(results.rglob("config.json"))
            if load_config(path.parent)["status"] == "complete"]
    write_csv(results / "runs.csv", rows)
    table = markdown_table(
        ["Run", "Filter", "Layers", "Epochs", "LR", "Mean r", "Gain vs. analytical", "Improved"],
        [[f"[`{row['run']}`]({row['run']}/summary.md)", row["filter"], row["hidden_sizes"], row["epochs"],
          row["learning_rate"], f"{row['mean_learned_r']:.6f}", f"{row['mean_gain_r']:+.6f}",
          f"{row['n_improved']}/{row['n_subjects']}"] for row in rows])
    readme, start, end = results / "README.md", "<!-- runs:start -->", "<!-- runs:end -->"
    if readme.is_file():
        head, rest = readme.read_text(encoding="utf-8").split(start)
        tail = rest.split(end)[1]
        readme.write_text("\n".join([head + start, *table, end + tail]), encoding="utf-8")


def index_row(results, run_dir):
    """Describe one saved run without loading its predictions."""
    config = load_config(run_dir)
    run_id = run_dir.relative_to(results).as_posix()
    row = {"run": run_id, "old_id": config.get("original", {}).get("old_id", ""),
           "experiment": run_id.split("/")[0], "status": config["status"], "cache_sha256": config["cache_sha256"]}
    if config["evaluation"] == "nested_cross_validation":
        scores = read_csv(run_dir / "tables/outer_subject_scores.csv")
        analytical, learned, gain = ([float(score[key]) for score in scores]
                                     for key in ("analytical_r", "selected_mlp_r", "raw_r_difference"))
        return {**row, "evaluation": "nested", "filter": "MLP (selected)", "graph_filter": "mlp",
                "local_filter": "analytical", "form": "free", "size": "", "hidden_sizes": "", "harmonics": 0,
                "local_harmonics": "", "tau_e_conditioned": False, "epochs": "", "learning_rate": "",
                "seed": config["protocol"]["training_seed"], "n_subjects": len(scores),
                "mean_analytical_r": np.mean(analytical), "mean_learned_r": np.mean(learned),
                "mean_gain_r": np.mean(gain), "n_improved": sum(value > 0 for value in gain)}
    scores = read_csv(run_dir / "tables/subject_scores.csv")
    training, slots = config["training_config"], config["model_config"]["filters"]
    graph, local = slots["graph"], slots["local"]
    learned = learned_options(config["model_config"])
    widths = learned[0].get("hidden_sizes", [])
    size = {(32,): "small", (128,) * 3: "medium", (128,) * 5: "large"}.get(tuple(widths), "")
    return {**row, "evaluation": "loocv", "filter": display_name(config["model_config"]),
            "graph_filter": graph["type"], "local_filter": local["type"], "form": learned[0].get("form", "free"),
            "size": size, "hidden_sizes": str(widths) if widths else "",
            "harmonics": graph.get("harmonics", "" if graph["type"] == "analytical" else 0),
            "local_harmonics": graph["harmonics"] if local["type"] == "shared" else local.get("harmonics", ""),
            "tau_e_conditioned": any(options.get("tau_e_conditioned", False) for options in learned),
            "epochs": training["epochs"], "learning_rate": training["learning_rate"], "seed": training["seed"],
            "n_subjects": len(scores), "mean_analytical_r": config["mean_analytical_correlation"],
            "mean_learned_r": config["mean_learned_correlation"],
            "mean_gain_r": config["mean_correlation_difference"],
            "n_improved": sum(float(score["correlation_difference"]) > 0 for score in scores)}


# Files


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, digits=None):
    """Write rows as they are, or with floats rounded to ``digits`` significant digits."""
    if digits:
        rows = [{key: f"{value:.{digits}g}" if isinstance(value, float) else value
                 for key, value in row.items()} for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(header, rows):
    return ["| " + " | ".join(str(cell) for cell in line) + " |"
            for line in (header, ["---"] * len(header), *rows)]
