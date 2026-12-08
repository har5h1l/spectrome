"""Plot saved graph-filter shapes and measure per-bin harmonic content."""

import argparse
from pathlib import Path

import numpy as np
from scipy.fft import dct
import torch

from ..paths import RESULTS
from .index import select_runs
from .loading import load_loocv_run, load_run_config
from .reports import analytical_graph_filter, write_csv

CAP = 8


def harmonic_energy(values):
    """Return each non-DC mode's share of complex filter energy on the sampled grid.

    DCT-I gives cosine modes over the interval from the first to the last
    frequency. Weight the two endpoints by one half in the squared norm.
    Applied to a complex response, mode energy sums its real and imaginary
    components. A constant response has no non-DC energy.
    """
    samples = np.array(values, dtype=np.complex128, copy=True)
    if samples.shape[-1] < 2 or not np.isfinite(samples).all():
        raise ValueError("Harmonic energy requires at least two finite samples")
    samples[..., [0, -1]] /= np.sqrt(2)
    energy = np.abs(dct(samples, axis=-1, type=1, norm="ortho")) ** 2
    non_dc = energy[..., 1:]
    total = non_dc.sum(axis=-1, keepdims=True)
    return np.divide(non_dc, total, out=np.zeros_like(non_dc),
                     where=total > np.finfo(float).eps ** 2 * energy.sum(axis=-1, keepdims=True))


def reference_rows():
    """Select the matched frequency-only MLPs and both per-bin rates from the run index."""
    rows = select_runs()
    mlps = [
        row for row in rows if row["experiment"] == "graph_mlp"
        and row["run"].startswith("graph_mlp/sweep/")
        and row["local_filter"] == "analytical" and row["tau_e_conditioned"] == "False"
        and row["epochs"] == "5000" and float(row["learning_rate"]) == 0.0003
        and row["size"] in {"small", "medium", "large"}
    ]
    per_bin = [row for row in rows if row["experiment"] == "analytical_baselines"
               and row["graph_filter"] == "per_bin" and row["evaluation"] == "loocv"]
    order = ("small", "medium", "large")
    if sorted(row["size"] for row in mlps) != sorted(order) or len(per_bin) != 2:
        raise ValueError("The run index must contain the three matched MLPs and both per-bin rates")
    return sorted(mlps, key=lambda row: order.index(row["size"])) + sorted(
        per_bin, key=lambda row: float(row["learning_rate"]))


def plot_shapes(path, curves):
    """Overlay across-subject magnitudes and phase of the mean complex response."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6.1), layout="constrained")
    colors = ("#273443", "#4477AA", "#228866", "#8758A6", "#C76715", "#A93854")
    for (label, hz, values, grid_only), color in zip(curves, colors, strict=True):
        magnitudes = np.abs(values)
        mean = magnitudes.mean(axis=0)
        phase = np.unwrap(np.angle(values.mean(axis=0)))
        style = {"marker": ".", "linestyle": "none", "markersize": 5.5} if grid_only else {}
        axes[0].plot(hz, mean, label=label, color=color, **style)
        axes[1].plot(hz, phase, color=color, **style)
        if label == "Analytical":
            sd = magnitudes.std(axis=0, ddof=1)
            axes[0].fill_between(hz, mean - sd, mean + sd, where=mean > sd, color=color, alpha=0.12)
    for axis in axes:
        axis.axvspan(30, 45, color="#C38F51", alpha=0.10)
        axis.set_xlim(1.5, 45.5)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_title("Held-out graph filters")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean magnitude")
    axes[0].legend(ncol=2, fontsize=8, frameon=False)
    axes[1].set_ylabel("Phase of mean response (rad)")
    axes[1].set_xlabel("Frequency (Hz)")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_harmonics(path, energies):
    """Show contributions per harmonic with the K=8 boundary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    colors = {"Analytical": "#273443"}
    for label, energy in energies:
        # A deviation curve shares its fit's color, dashed.
        fit = label.removesuffix(" minus analytical")
        if fit not in colors:
            colors[fit] = ("#C76715", "#A93854")[len(colors) - 1]
        color = colors[fit]
        harmonics = np.arange(1, energy.shape[-1] + 1)
        axis.semilogy(harmonics, energy.mean(axis=0), "--" if fit != label else ".-",
                      color=color, label=label)
    axis.axvline(CAP + 0.5, linestyle=":", color="#555555")
    axis.axvspan(CAP + 0.5, harmonics[-1] + 0.5, color="#C38F51", alpha=0.10)
    axis.set(xlim=(0.5, harmonics[-1] + 0.5), xlabel="Cosine mode k",
             ylabel="Mean share of non-DC energy", title="Harmonic content on the 40 fitted frequencies")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "analysis/filter_shape")
    args = parser.parse_args(argv)
    curves, energies, fold_rows = [], [], []
    for row in reference_rows():
        run_dir = RESULTS / row["run"]
        result, cache = load_loocv_run(run_dir, load_run_config(run_dir))
        folds = result["folds"]
        ids = [fold["held_out_subject_id"] for fold in folds]
        measured = cache["frequencies_hz"]
        dense_hz = torch.arange(20, 451, dtype=torch.float64) / 10
        if not curves:
            subjects = {subject["subject_id"]: subject for subject in cache["subjects"]}
            baseline = np.stack([analytical_graph_filter(subjects[subject_id], dense_hz)
                                 for subject_id in ids])
            baseline_grid = np.stack([analytical_graph_filter(subjects[subject_id], measured)
                                      for subject_id in ids])
            curves.append(("Analytical", dense_hz.numpy(), baseline, False))
            analytical_energy = harmonic_energy(baseline_grid)
            energies.append(("Analytical", analytical_energy))
            expected_ids, expected_grid = ids, measured
        if ids != expected_ids or not torch.equal(measured, expected_grid):
            raise ValueError(f"Subjects or frequencies differ for {row['run']}")
        if row["graph_filter"] == "per_bin":
            label = f"Per-bin, LR {float(row['learning_rate']):g}"
            values = np.stack([fold["Fe_graph"].numpy() for fold in folds])
            curves.append((label, measured.numpy(), values, True))
            energy = harmonic_energy(values)
            # The plan's check: what the learned filter adds to the analytical kernel.
            deviation = harmonic_energy(values - baseline_grid)
            energies.append((label, energy))
            energies.append((f"{label} minus analytical", deviation))
            for fold, item, change, control in zip(folds, energy, deviation, analytical_energy,
                                                   strict=True):
                fold_rows.append({
                    "run": row["run"], "fold": fold["fold"], "subject_id": fold["held_out_subject_id"],
                    "share_above_k8": item[CAP:].sum(),
                    "deviation_share_above_k8": change[CAP:].sum(),
                    "analytical_share_above_k8": control[CAP:].sum(),
                })
        else:
            dense = [fold["dense_filter"] for fold in folds]
            if any(not torch.equal(item["frequencies_hz"], dense_hz) for item in dense):
                raise ValueError(f"Dense frequency grid differs for {row['run']}")
            values = np.stack([item["Fe_graph"][subject_id].numpy()
                               for item, subject_id in zip(dense, ids, strict=True)])
            curves.append((f"Graph MLP, {row['size']}", dense_hz.numpy(), values, False))

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "per_fold_harmonics.csv", fold_rows)
    write_csv(args.output / "harmonic_energy.csv", [
        {"filter": label, "harmonic": k, "mean_share": values.mean(),
         "subject_sd_share": values.std(ddof=1)}
        for label, energy in energies for k, values in enumerate(energy.T, start=1)
    ])
    plot_shapes(args.output / "filter_shapes.png", curves)
    plot_harmonics(args.output / "harmonic_energy.png", energies)
    for label, energy in energies:
        above_cap = energy[:, CAP:].sum(axis=-1)
        print(f"{label}: mean {above_cap.mean():.2%} above k={CAP}, "
              f"range {above_cap.min():.2%} to {above_cap.max():.2%}")
    print(f"Wrote filter-shape and harmonic diagnostics to {args.output}")


if __name__ == "__main__":
    main()
