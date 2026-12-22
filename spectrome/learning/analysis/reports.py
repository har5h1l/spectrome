"""Report tables, summary text, and plot inputs for verified runs."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from spectrome.filters import display_name, gamma_kernel

from ..spectra import transform_spectra
from .loading import validate_loocv_results
from .nested import summarize_outer_scores


def normalize_spectra(values):
    transformed = transform_spectra(values)
    norms = transformed.norm(dim=-1, keepdim=True)
    if not torch.isfinite(transformed).all() or (norms <= 1e-12).any():
        raise ValueError("Analysis requires finite, nonconstant regional spectra")
    return transformed / norms


def regional_scores(prediction, target):
    return (normalize_spectra(prediction) * normalize_spectra(target)).sum(dim=-1)


def analytical_filter(subject, frequencies):
    """The subject's shape-2 kernel, the control for either slot."""
    return gamma_kernel(2 * torch.pi * frequencies, 2, subject["parameters"]["tau_e"])


def prepare_cohort_plot_series(subject_records, subjects, series_specs):
    """Validate common region order, then normalize each region before averaging.

    Return node indices and arrays with subject, region, and frequency axes.
    The subject axis remains the sampling unit for standard-deviation bands.
    """
    nodes = subjects[subject_records[0]["held_out_subject_id"]]["observed_regions"]
    if any(not torch.equal(subjects[f["held_out_subject_id"]]["observed_regions"], nodes)
           for f in subject_records):
        raise ValueError("Across-subject spectra require identical observed region order")
    if len(subject_records) < 2:
        raise ValueError("Across-subject sample SD requires at least two subjects")
    cohort_series = []
    for label, key, color, linestyle in series_specs:
        values = torch.stack([
            normalize_spectra(subjects[f["held_out_subject_id"]][key]
                                if label == "MEG" else f[key]) for f in subject_records
        ]).numpy()  # subjects x regions x frequencies
        cohort_series.append((label, values, color, linestyle))

    return nodes, cohort_series


def subject_plot_rows(subject_id, n_regions, region_rows=None):
    """Validate a plot directory name and choose explicit observed-region rows."""
    if Path(subject_id).name != subject_id or subject_id in (".", "..") or "\\" in subject_id:
        raise ValueError("Subject ID must be a safe directory name")
    rows = list(region_rows) if region_rows is not None else sorted({0, n_regions // 2, n_regions - 1})
    if not rows or any(not isinstance(row, int) or row < 0 or row >= n_regions for row in rows):
        raise ValueError("region_rows must be nonempty valid zero-based observed rows")
    return rows


@torch.no_grad()
def loocv_report_rows(results, cache):
    """Build subject, region, history, and filter rows from checked LOOCV data."""
    results, cache, subjects = validate_loocv_results(results, cache)
    subject_rows, region_rows, history_rows, filter_rows = [], [], [], []
    for fold in results["folds"]:
        subject = subjects[fold["held_out_subject_id"]]
        base = {"fold": fold["fold"], "subject_id": subject["subject_id"]}
        analytical = regional_scores(fold["analytical_prediction"], subject["empirical_meg"])
        learned = regional_scores(fold["learned_prediction"], subject["empirical_meg"])
        if (not np.isclose(analytical.mean().item(), fold["analytical_correlation"], atol=1e-10, rtol=1e-8)
                or not np.isclose(learned.mean().item(), fold["learned_correlation"], atol=1e-10, rtol=1e-8)):
            raise ValueError("Recomputed scores differ from saved results; check the cache")
        subject_rows.append({**base, "n_training_subjects": len(fold["training_subject_ids"]),
                             "n_regions": analytical.numel(),
                             "analytical_training_correlation": fold.get("analytical_training_correlation", ""),
                             "learned_training_correlation": fold.get("learned_training_correlation", ""),
                             "analytical_correlation": analytical.mean().item(),
                             "learned_correlation": learned.mean().item(),
                             "correlation_difference": (learned.mean() - analytical.mean()).item()})
        for row, node in enumerate(subject["observed_regions"].tolist()):
            region_rows.append({**base, "meg_region_row": row, "model_node_index": node,
                                "analytical_correlation": analytical[row].item(),
                                "learned_correlation": learned[row].item(),
                                "correlation_difference": (learned[row] - analytical[row]).item()})
        history_rows.extend({**base, **entry} for entry in fold["history"])
        for slot in ("graph", "local"):
            values = fold[f"Fe_{slot}"]
            if values is not None:
                filter_rows.extend(filter_value_rows({**base, "slot": slot}, subject,
                                                     cache["frequencies_hz"], values))
    tables = {"subject_scores": subject_rows, "region_scores": region_rows,
              "training_history": history_rows, "filter_values": filter_rows}
    dense_rows = [row for fold in results["folds"] for row in dense_filter_rows(
        fold.get("dense_filter"), subjects, {"fold": fold["fold"]})]
    if dense_rows:
        tables["dense_filter_values"] = dense_rows
    return tables


def filter_value_rows(base, subject, frequencies, learned):
    """Export complex responses and their magnitude and phase."""
    control = analytical_filter(subject, frequencies)
    analytical_parts = (control.real, control.imag, control.abs(), control.angle())
    learned_parts = (learned.real, learned.imag, learned.abs(), learned.angle())
    labels = ("real", "imaginary", "magnitude", "phase_rad")
    return [
        {**base, "frequency_hz": hz,
         **dict(zip((f"analytical_{name}" for name in labels), analytical)),
         **dict(zip((f"learned_{name}" for name in labels), values))}
        for hz, analytical, values in zip(frequencies.tolist(), zip(*(part.tolist() for part in analytical_parts)),
                                          zip(*(part.tolist() for part in learned_parts)))
    ]


def dense_filter_rows(dense, subjects, base):
    if dense is None:
        return []
    return [
        row for slot in ("graph", "local") for subject_id, values in dense.get(f"Fe_{slot}", {}).items()
        for row in filter_value_rows({**base, "subject_id": subject_id, "slot": slot},
                                     subjects[subject_id], dense["frequencies_hz"], values)
    ]


def nested_report_rows(results, verified_rows):
    """Build outer scores, candidate choices, inner scores, and refit histories."""
    outer_rows = [{
        "outer_fold": row["outer_fold"],
        "subject_id": row["subject_id"],
        "selected_candidate_id": row["selected_candidate_id"],
        "n_regions": row["n_regions"],
        "analytical_r": row["analytical_r"],
        "selected_mlp_r": row["learned_r"],
        "raw_r_difference": row["raw_r_difference"],
    } for row in verified_rows]
    candidate_rows, inner_rows, history_rows = [], [], []
    for outer in results["outer_folds"]:
        inner_fold_for_subject = {
            subject_id: inner["inner_fold"]
            for inner in outer["inner_splits"]
            for subject_id in inner["validation_subject_ids"]
        }
        for candidate in results["candidates"]:
            candidate_id = candidate["candidate_id"]
            selected = candidate_id == outer["selected_candidate_id"]
            candidate_rows.append({
                "outer_fold": outer["outer_fold"],
                "candidate_id": candidate_id,
                "selected": selected,
                "mean_inner_raw_r": outer["candidate_mean_raw_r"][candidate_id],
                "model_config": json.dumps(candidate["model_config"], sort_keys=True),
                "training_config": json.dumps(candidate["training_config"], sort_keys=True),
            })
            inner_rows.extend({
                "outer_fold": outer["outer_fold"],
                "inner_fold": inner_fold_for_subject[row["subject_id"]],
                "candidate_id": candidate_id,
                "subject_id": row["subject_id"],
                "validation_r": row["r"],
                "selected": selected,
            } for row in outer["candidate_scores"][candidate_id])
        history_rows.extend({
            "outer_fold": outer["outer_fold"], **entry
        } for entry in outer["outer_refit"]["training_history"])

    tables = {"outer_subject_scores": outer_rows, "candidate_selection": candidate_rows,
              "inner_subject_scores": inner_rows, "training_history": history_rows}
    inner_history = [
        {"outer_fold": outer["outer_fold"], "candidate_id": fit["candidate_id"],
         "inner_fold": fit["inner_fold"], **entry}
        for outer in results["outer_folds"] for fit in outer.get("inner_training_history", [])
        for entry in fit["history"]
    ]
    if inner_history:
        tables["inner_training_history"] = inner_history
    return tables


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_report_tables(output_dir, tables):
    """Write each named row collection to its corresponding CSV file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {name: write_csv(output_dir / f"{name}.csv", rows) for name, rows in tables.items()}


def loocv_summary_lines(config, results):
    """Describe one fixed-configuration evaluation and its diagnostic figures."""
    analytical = np.array([fold["analytical_correlation"] for fold in results["folds"]])
    learned = np.array([fold["learned_correlation"] for fold in results["folds"]])
    difference = learned - analytical
    training = config["training_config"]
    label = display_name(config["model_config"])
    lines = ["# Run summary", "",
             f"Run: `{config['id']}`.", "",
             f"LOOCV: {len(difference)} subjects; {training['epochs']} fixed epochs; seed {training['seed']}.",
             f"Model settings: `{json.dumps(config['model_config'], sort_keys=True)}`. "
             f"Adam learning rate: {training['learning_rate']}.", "",
             "| Held-out measure | Value |", "|---|---:|",
             f"| Mean analytical r | {analytical.mean():.6f} |",
             f"| Mean {label} r | {learned.mean():.6f} |",
             f"| Mean difference ({label} − analytical) | {difference.mean():.6f} |",
             f"| Median difference | {np.median(difference):.6f} |",
             f"| Subjects improved | {int((difference > 0).sum())}/{len(difference)} |", "",
             "Each score is the mean spectral correlation over the subject's observed regions. "
             "The seven fitted SGM parameters stay fixed. "
             "This evaluates filter transfer conditional on those supplied fitted parameters.", "",
             "## Figures", "",
             "- [Held-out scores](figures/summary/held_out_scores.png): "
             "A, paired scores; B, identity comparison with equal axes; C, subject differences.",
             "- [Training curves](figures/summary/training_curves.png): "
             "gray fold curves and black mean; loss is measured before each optimizer step.",
             "- [Across-subject spectra](figures/summary/spectra_across_subjects.png): "
             "normalize each regional spectrum, average regions within each subject, then show "
             "the mean ± one sample SD across subjects (equal subject weights).",
             "- [Regional spectra](figures/summary/spectra_by_region.png): "
             "each observed region separately, with mean ± one sample SD across subjects. "
             f"Both summaries show MEG, analytical and held-out {label} shapes, not absolute power; "
             "bands describe subject variation, not confidence intervals.",
             "## Saved data", "",
             "- [Subject scores](tables/subject_scores.csv)",
             "- [Region scores and model-node indices](tables/region_scores.csv)",
             "- [Training history](tables/training_history.csv)",
             "- [Complex filter values](tables/filter_values.csv)",
             "- [Configuration and original training-source hashes](config.json)", ""]
    return lines


def nested_summary_lines(config, results, verified_rows):
    """Describe final held-out performance and link its saved outputs."""
    summary_metrics = summarize_outer_scores(
        verified_rows, [candidate["candidate_id"] for candidate in results["candidates"]]
    )
    selected_counts = summary_metrics["selected_candidate_counts"]
    lines = [
        "# Nested evaluation summary", "",
        f"Run: `{config['id']}`.", "",
        f"Outer evaluation: {len(verified_rows)} subject predictions across {len(results['outer_folds'])} folds.",
        f"Inner selection: {results['protocol']['inner_folds']} balanced subject folds per outer fold.",
        "Candidates are ranked by the pooled mean raw subject spectral correlation. "
        "Each subject has equal weight. The first declared candidate wins an exact tie.", "",
        "| Outer measure | Value |", "|---|---:|",
        f"| Mean analytical r | {summary_metrics['mean_analytical_r']:.6f} |",
        f"| Mean selected MLP r | {summary_metrics['mean_selected_mlp_r']:.6f} |",
        f"| Mean raw-r difference | {summary_metrics['mean_raw_r_difference']:.6f} |", "",
        "## Selected configurations", "",
        "| Candidate | Outer subjects |", "|---|---:|",
        *[f"| `{candidate_id}` | {count} |" for candidate_id, count in selected_counts.items()], "",
        "Outer predictions are evaluated once after selection and fresh refitting. "
        "Inner scores are selection evidence; outer scores are evaluation evidence.",
        "The cohort has already informed prior model choices, and fitted SGM parameters "
        "come from MEG, so nested evaluation does not create an untouched cohort or "
        "establish structure-only prediction.", "",
        "Across-subject means weight subjects equally. Correlations describe spectral shape, "
        "not calibrated absolute power.", "",
    ]
    if results.get("statistics"):
        lines.extend(["## Declared comparisons", ""])
        for item in results["statistics"]:
            pvalue = item.get("p_value_unadjusted")
            value = "undefined" if pvalue is None else f"{pvalue:.6g}"
            lines.append(
                f"- `{item['contrast']}`: n={item['n_subject_pairs']}, "
                f"t({item['degrees_of_freedom']})={item['t_statistic']}, "
                f"unadjusted p={value}; exploratory because outer training sets overlap."
            )
        lines.append("")
    lines.extend([
        "## Saved tables", "",
        "- [Outer subject scores](tables/outer_subject_scores.csv)",
        "- [Candidate selection and inner means](tables/candidate_selection.csv)",
        "- [Inner subject scores](tables/inner_subject_scores.csv)",
        "- [Outer-refit training histories](tables/training_history.csv)",
        "- [Versioned result record](results.pt)",
        "- [Configuration and provenance](config.json)", "",
    ])
    lines.extend([
        "## Figures", "",
        "- [Outer-refit loss curves](figures/summary/training_curves.png): one curve per outer model; "
        "a mean is shown only when epoch grids match.",
        "- [Held-out scores](figures/summary/held_out_scores.png): paired scores and subject differences.",
        "- [Across-subject spectra](figures/summary/spectra_across_subjects.png): "
        "normalize each region, average regions within each subject, then show mean ± one sample SD "
        "across subjects. The bands describe subject variation, not confidence intervals.",
        "- [Regional spectra](figures/summary/spectra_by_region.png): the same summary for each region.",
        "",
    ])
    return lines

@torch.no_grad()
def export_results(results, cache, output_dir):
    """Export checked LOOCV subject, region, history and filter tables."""
    return write_report_tables(output_dir, loocv_report_rows(results, cache))


def analyze_run(run_dir, *, per_subject=False):
    """Verify saved predictions, then write their tables, figures and summary."""
    from ..training.records import read_run_cache
    from .loading import load_loocv_run, load_run_config
    from .nested import load_nested_run
    from .plots import plot_nested_results, plot_results

    run_dir = Path(run_dir)
    config = load_run_config(run_dir)
    if config["evaluation"] == "nested_cross_validation":
        results, rows = load_nested_run(run_dir, config)
        cache = read_run_cache(config)
        tables = nested_report_rows(results, rows)
        subjects = {subject["subject_id"]: subject for subject in cache["subjects"]}
        dense_rows = [row for outer in results["outer_folds"] for row in dense_filter_rows(
            outer.get("dense_filter"), subjects, {"outer_fold": outer["outer_fold"]})]
        if dense_rows:
            tables["dense_filter_values"] = dense_rows
        figures = plot_nested_results(results, cache, run_dir / "figures", per_subject=per_subject)
        lines = nested_summary_lines(config, results, rows)
    else:
        results, cache = load_loocv_run(run_dir, config)
        tables = loocv_report_rows(results, cache)
        figures = plot_results(results, cache, run_dir / "figures", per_subject=per_subject)
        lines = loocv_summary_lines(config, results)
    if "inner_training_history" in tables:
        lines.extend(["- [Recorded inner training losses](tables/inner_training_history.csv)", ""])
    if "dense_filter_values" in tables:
        lines.extend(["- [Dense MLP filter values](tables/dense_filter_values.csv)", ""])
    tables = write_report_tables(run_dir / "tables", tables)
    summary = run_dir / "summary.md"
    summary.write_text("\n".join(lines), encoding="utf-8")
    return {"tables": tables, "figures": figures, "summary": summary}
