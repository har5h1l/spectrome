"""Split each saved run's held-out misfit (1 - r) by frequency and band.

For one region let ``x`` and ``y`` be the predicted and measured spectra after
the loss transform (``transform_spectra``: magnitude, five-bin smoothing,
square root, demeaning), each scaled to unit norm. Then

    r = sum_f x_f y_f    and    1 - r = sum_f e_f,   e_f = (x_f - y_f)^2 / 2,

so ``e_f`` is frequency f's exact share of the region's misfit. Averaging over
regions gives each subject's ``1 - r`` split over the 40 frequencies; summing
within bands gives band shares. The smoothing mixes neighbouring bins, so the
shares describe the smoothed spectra. A bin on a band edge belongs to the
higher band.

Only saved held-out predictions and the measured spectra in the run's cache are
read; nothing is retrained or replayed. Each subject's per-frequency errors
must add up to ``1 - r`` saved in ``results.pt`` (to 1e-10), which checks that
predictions, targets and the transform line up.

Run from the repository root::

    python -m spectrome.learning.analysis.band_error
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..paths import RESULTS, repo_relative, repo_path
from ..spectra import transform_spectra
from .loading import validate_loocv_results
from .index import select_runs

BANDS = (("delta", 2.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0),
         ("beta", 13.0, 30.0), ("gamma", 30.0, float("inf")))
SUM_TOLERANCE = 1e-10
HIGH_HZ = 25.0
# The five-bin smoothing pads the last two bins with zeros.
PADDED_BINS = 2


def unit_shape(values):
    """Return the demeaned, unit-norm spectrum that the loss compares."""
    x = transform_spectra(values)
    return x / x.norm(dim=-1, keepdim=True)


def frequency_error(prediction, target):
    """Return ``e`` [R, F] with ``e.sum(-1) == 1 - r`` for each region."""
    return 0.5 * (unit_shape(prediction) - unit_shape(target)) ** 2


def band_index(frequencies_hz):
    """Return the band name of each frequency (edges go to the higher band)."""
    names = []
    for frequency in frequencies_hz:
        name = next((band for band, low, high in BANDS if low <= frequency < high), None)
        if name is None:
            raise ValueError(f"Frequency {frequency} Hz is outside the defined bands")
        names.append(name)
    return names


def run_frequency_errors(run_dir):
    """Return per-subject per-frequency misfit [S, F] for analytical and learned fits."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    cache_path = repo_path(config["cache_path"])
    if hashlib.sha256(cache_path.read_bytes()).hexdigest() != config["cache_sha256"]:
        raise ValueError(f"{run_dir}: cache hash differs from config.json")
    results, cache, subjects = validate_loocv_results(run_dir / config["results_path"], cache_path)
    errors = {"analytical": [], "learned": []}
    shapes = {"observed": [], "analytical": [], "learned": []}
    ids = []
    for fold in sorted(results["folds"], key=lambda fold: fold["held_out_subject_id"]):
        subject = subjects[fold["held_out_subject_id"]]
        ids.append(subject["subject_id"])
        for name, values in (("observed", subject["empirical_meg"]),
                             ("analytical", fold["analytical_prediction"]),
                             ("learned", fold["learned_prediction"])):
            shapes[name].append(unit_shape(values).mean(dim=0).numpy())
        for name in errors:
            e = frequency_error(fold[f"{name}_prediction"], subject["empirical_meg"]).mean(dim=0)
            saved = 1.0 - float(fold[f"{name}_correlation"])
            if abs(float(e.sum()) - saved) > SUM_TOLERANCE:
                raise ValueError(f"{run_dir}: {subject['subject_id']} {name} errors do not add "
                                 f"up to the saved 1 - r ({float(e.sum())} vs {saved})")
            errors[name].append(e.numpy())
    return {"subject_ids": ids, "frequencies_hz": results["frequencies_hz"].numpy(),
            "analytical": np.stack(errors["analytical"]), "learned": np.stack(errors["learned"]),
            "shapes": {name: np.stack(values).mean(axis=0) for name, values in shapes.items()}}


def band_rows(run, errors):
    """Summarize one run by band: mean misfit, share of the total, and gain."""
    bands = np.array(band_index(errors["frequencies_hz"]))
    analytical_total = errors["analytical"].sum(axis=1).mean()
    learned_total = errors["learned"].sum(axis=1).mean()
    rows = []
    for band, _, _ in BANDS:
        mask = bands == band
        analytical = errors["analytical"][:, mask].sum(axis=1)
        learned = errors["learned"][:, mask].sum(axis=1)
        reduction = analytical - learned
        rows.append({
            "run": run, "band": band, "n_bins": int(mask.sum()),
            "analytical_error": analytical.mean(), "learned_error": learned.mean(),
            "analytical_share": analytical.mean() / analytical_total,
            "learned_share": learned.mean() / learned_total,
            "analytical_error_per_bin": analytical.mean() / mask.sum(),
            "learned_error_per_bin": learned.mean() / mask.sum(),
            "error_reduction": reduction.mean(), "error_reduction_sd": reduction.std(ddof=1),
            "share_of_total_reduction": reduction.mean() / (analytical_total - learned_total),
            "n_subjects_improved": int((reduction > 0).sum()), "n_subjects": len(reduction),
        })
    return rows


def high_frequency_row(run, errors):
    """Summarize misfit above 25 Hz, with and without the zero-padded end bins."""
    high = errors["frequencies_hz"] > HIGH_HZ
    interior = high.copy()
    interior[-PADDED_BINS:] = False
    row = {"run": run, "n_subjects": len(errors["analytical"])}
    for name, mask in (("above_25hz", high), ("above_25hz_without_end_bins", interior)):
        analytical = errors["analytical"][:, mask].sum(axis=1)
        learned = errors["learned"][:, mask].sum(axis=1)
        row.update({f"analytical_error_{name}": analytical.mean(),
                    f"learned_error_{name}": learned.mean(),
                    f"n_improved_{name}": int((analytical > learned).sum())})
    return row


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6g}" if isinstance(value, float) else value
                             for key, value in row.items()})


def _plot(path, frequencies, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    first = next(iter(runs.values()))
    top.plot(frequencies, first["analytical"].mean(axis=0), color="black", lw=2, label="Analytical")
    colors = plt.get_cmap("tab20").colors
    for index, (run, errors) in enumerate(runs.items()):
        style = {"lw": 1.2, "color": colors[index % len(colors)], "label": run}
        top.plot(frequencies, errors["learned"].mean(axis=0), **style)
        bottom.plot(frequencies, (errors["analytical"] - errors["learned"]).mean(axis=0), **style)
    for axis in (top, bottom):
        for _, low, _ in BANDS[1:]:
            axis.axvline(low, color="0.8", lw=0.8, zorder=0)
    bottom.axhline(0, color="black", lw=0.8)
    top.set_ylabel("Mean misfit per frequency (share of 1 - r)")
    bottom.set_ylabel("Misfit reduction vs analytical")
    bottom.set_xlabel("Frequency (Hz)")
    top.legend(fontsize=7, ncol=2)
    top.set_title("Held-out misfit by frequency (36 subjects, mean over regions)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_high_frequency(path, frequencies, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4))
    shown = frequencies >= 20
    first = next(iter(runs.values()))
    left.plot(frequencies[shown], first["shapes"]["observed"][shown], color="black", lw=2.4,
              label="Observed MEG")
    curves = [("Analytical", first["shapes"]["analytical"], first["analytical"])] + [
        (run, errors["shapes"]["learned"], errors["learned"]) for run, errors in runs.items()]
    colors = plt.get_cmap("tab10" if len(curves) <= 10 else "tab20").colors
    for index, (label, shape, error) in enumerate(curves):
        style = {"color": colors[index % len(colors)], "lw": 1.6}
        left.plot(frequencies[shown], shape[shown], label=label, **style)
        right.plot(frequencies[shown], error.mean(axis=0)[shown], **style)
    left.set(title="Mean spectrum used by the loss", ylabel="Normalized sqrt spectrum")
    right.set(title="Held-out misfit per frequency", ylabel="Share of 1 - r")
    for axis in (left, right):
        axis.axvline(HIGH_HZ, color="0.7", lw=0.8, zorder=0)
        axis.set(xlabel="Frequency (Hz)", xlim=(20, frequencies[-1]))
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=7,
               frameon=False)
    fig.set_layout_engine("constrained")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*",
                        help="run folders relative to results/")
    parser.add_argument("--experiment")
    parser.add_argument("--output", type=Path, default=RESULTS / "analysis/band_error")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    available = {row["run"]: row for row in select_runs(experiment=args.experiment)
                 if row["evaluation"] == "loocv"}
    selected = args.runs or list(available)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available):
        parser.error("select unique completed LOOCV runs from runs.csv")
    if len({available[run]["cache_sha256"] for run in selected}) != 1:
        parser.error("selected runs must use the same cache")
    runs = {run: run_frequency_errors(RESULTS / run) for run in selected}
    frequencies = next(iter(runs.values()))["frequencies_hz"]
    baselines = [errors["analytical"] for errors in runs.values()]
    if any(not np.allclose(b, baselines[0], atol=1e-12) for b in baselines):
        raise ValueError("Runs disagree on the analytical baseline misfit")
    rows = [row for run, errors in runs.items() for row in band_rows(run, errors)]
    _write_csv(args.output / "bands.csv", rows)
    frequency_rows = [
        {"run": run, "frequency_hz": float(f), "band": band,
         "analytical_error": float(errors["analytical"][:, i].mean()),
         "learned_error": float(errors["learned"][:, i].mean())}
        for run, errors in runs.items()
        for i, (f, band) in enumerate(zip(frequencies, band_index(frequencies)))
    ]
    _write_csv(args.output / "per_frequency.csv", frequency_rows)
    _plot(args.output / "per_frequency.png", frequencies, runs)
    _write_csv(args.output / "high_frequency.csv",
               [high_frequency_row(run, errors) for run, errors in runs.items()])
    _plot_high_frequency(args.output / "spectra_above_25hz.png", frequencies, runs)
    print(f"Wrote band, per-frequency and above-25 Hz tables and figures to {repo_relative(args.output)}")


if __name__ == "__main__":
    main()
