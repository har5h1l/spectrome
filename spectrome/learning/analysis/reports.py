"""Report tables, summary text, and plot inputs for verified runs."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from spectrome.filters import display_name

from ..paths import RESULTS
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


def analytical_graph_filter(subject, frequencies):
    tau_e = subject["parameters"]["tau_e"]
    omega = 2 * torch.pi * frequencies
    return (1 / tau_e**2) / (1j * omega + 1 / tau_e)**2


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
        control = analytical_graph_filter(subject, cache["frequencies_hz"])
        for frequency, baseline, value in zip(cache["frequencies_hz"], control, fold["Fe_graph"]):
            filter_rows.append({**base, "frequency_hz": frequency.item(),
                                "analytical_real": baseline.real.item(),
                                "analytical_imaginary": baseline.imag.item(),
                                "analytical_magnitude": baseline.abs().item(),
                                "analytical_phase_rad": baseline.angle().item(),
                                "learned_real": value.real.item(),
                                "learned_imaginary": value.imag.item(),
                                "learned_magnitude": value.abs().item(),
                                "learned_phase_rad": value.angle().item()})
    return {"subject_scores": subject_rows, "region_scores": region_rows,
            "training_history": history_rows, "filter_values": filter_rows}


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
        "prediction_path": row["prediction_path"],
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

    return {"outer_subject_scores": outer_rows, "candidate_selection": candidate_rows,
            "inner_subject_scores": inner_rows, "outer_refit_history": history_rows}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_report_tables(output_dir, tables):
    """Write each named row collection to its corresponding CSV file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {name: write_csv(output_dir / f"{name}.csv", rows) for name, rows in tables.items()}


def _run_label(run_dir):
    """Name a run by its folder under ``results/`` (ladder folders are just ``lr1e-2``)."""
    path = Path(run_dir).resolve()
    return path.relative_to(RESULTS).as_posix() if path.is_relative_to(RESULTS) else path.name


def loocv_summary_lines(run_dir, config, results):
    """Describe one fixed-configuration evaluation and its diagnostic figures."""
    analytical = np.array([fold["analytical_correlation"] for fold in results["folds"]])
    learned = np.array([fold["learned_correlation"] for fold in results["folds"]])
    difference = learned - analytical
    training = config["training_config"]
    label = display_name(config["model_config"])
    lines = ["# Run summary", "",
             f"Run: `{_run_label(run_dir)}`.", "",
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
             "The seven fitted SGM parameters and local analytical filter stay fixed. "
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
             "- [Subject figures](figures/subjects/): spectra and filter magnitude/phase for every subject. "
             "Spectra use the first, middle and last observed rows (zero-based). "
             "Magnitude, smoothing, square root, demeaning and unit norm produce the displayed shape; "
             "these are not absolute power spectra. Filter phase is unwrapped, and the analytical "
             "filter uses the held-out subject's fixed tau_e.", "",
             "## Saved data", "",
             "- [Subject scores](tables/subject_scores.csv)",
             "- [Region scores and model-node indices](tables/region_scores.csv)",
             "- [Training history](tables/training_history.csv)",
             "- [Complex filter values](tables/filter_values.csv)",
             "- [Configuration and original training-source hashes](config.json)", ""]
    return lines


def nested_summary_lines(run_dir, results, verified_rows):
    """Describe final held-out performance and link its saved outputs."""
    summary_metrics = summarize_outer_scores(
        verified_rows, [candidate["candidate_id"] for candidate in results["candidates"]]
    )
    selected_counts = summary_metrics["selected_candidate_counts"]
    lines = [
        "# Nested evaluation summary", "",
        f"Run: `{_run_label(run_dir)}`.", "",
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
        "- [Outer-refit training histories](tables/outer_refit_history.csv)",
        "- [Versioned result record](nested_results.json)",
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
        "- [Subject figures](figures/subjects/): spectra and filter magnitude/phase for every subject.", "",
    ])
    return lines
