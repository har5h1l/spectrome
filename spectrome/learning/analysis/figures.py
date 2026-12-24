"""Every figure in the reports. Each function takes numbers and returns a figure.

``analysis`` is the dictionary that ``report.analyse`` builds for one run. A
comparison figure takes ``panels``: one ``(row name, {label: analysis})`` pair
per row of the comparison.

One style everywhere: observed spectra are black, the analytical model is a
dashed grey-blue line, and learned models take the colours in ``LABEL_COLORS``
in the order of their labels.
"""

import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

from .metrics import BANDS, HIGH_HZ, JUMP, filter_shape

OBSERVED = {"color": "black", "linewidth": 1.8}
ANALYTICAL = {"color": "#6C7F99", "linewidth": 1.6, "linestyle": (0, (5, 2))}
LABEL_COLORS = ("#D55E00", "#0072B2", "#009E73", "#CC79A7")  # colourblind-safe (Okabe-Ito)
STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
    "xtick.color": "#555555", "ytick.color": "#555555", "axes.labelcolor": "#333333",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E7E7E7", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "figure.constrained_layout.use": True,
}


def new_figure(n_rows, n_columns, width, height, **options):
    """Open a grid of panels in the shared style; ``width`` and ``height`` are per panel."""
    plt.rcdefaults()
    plt.rcParams.update(STYLE)
    return plt.subplots(n_rows, n_columns, figsize=(width * n_columns, height * n_rows),
                        squeeze=False, **options)


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


# One run


def held_out_scores(analysis):
    """Paired subject scores, and each subject's gain from smallest to largest."""
    analytical, learned = analysis["scores"]["analytical"], analysis["scores"]["learned"]
    gain = np.sort(learned - analytical)
    figure, ((paired, gains),) = new_figure(1, 2, 4.4, 3.4, width_ratios=(1, 1.5))
    figure.suptitle(f"Held-out scores: {analysis['name']}", fontsize=10)

    paired.plot([0, 1], [analytical, learned], color="#CCCCCC", linewidth=0.7, zorder=1)
    for x, values, color in ((0, analytical, ANALYTICAL["color"]), (1, learned, LABEL_COLORS[0])):
        paired.scatter(np.full(len(values), x), values, color=color, s=16, zorder=2)
        paired.plot([x - 0.12, x + 0.12], [values.mean()] * 2, color="black", linewidth=2, zorder=3)
        side = -1 if x == 0 else 1
        paired.annotate(f"{values.mean():.4f}", (x + 0.16 * side, values.mean()),
                        ha="right" if x == 0 else "left", va="center")
    paired.set(xticks=[0, 1], xticklabels=["Analytical", "Learned"], xlim=(-0.65, 1.65),
               ylabel="Spectral correlation r", title="Subject scores (bar: mean)")

    colors = np.where(gain > 0, LABEL_COLORS[0], ANALYTICAL["color"])
    gains.bar(np.arange(1, len(gain) + 1), gain, color=colors, width=0.75)
    gains.axhline(0, color="#777777", linewidth=0.8)
    gains.axhline(gain.mean(), color="black", linewidth=1.2, linestyle="--")
    gains.set(xlabel="Subjects, sorted by gain", ylabel="Learned r − analytical r",
              title=f"Gain: mean {gain.mean():+.4f}, higher in {(gain > 0).sum()}/{len(gain)}")
    return figure


def spectra_across_subjects(analysis):
    """Region-averaged spectral shapes: mean and SD over subjects."""
    figure, ((axis,),) = new_figure(1, 1, 6.6, 3.9)
    curves = (("Observed MEG", "observed", OBSERVED), ("Analytical", "analytical", ANALYTICAL),
              (analysis["name"], "learned", {"color": LABEL_COLORS[0]}))
    for label, key, style in curves:
        subject_curves = analysis["curves"][key]
        mean, sd = subject_curves.mean(axis=0), subject_curves.std(axis=0, ddof=1)
        axis.fill_between(analysis["hz"], mean - sd, mean + sd, color=style["color"], alpha=0.12, linewidth=0)
        axis.plot(analysis["hz"], mean, label=label, **style)
    axis.set(xlabel="Frequency (Hz)", ylabel="Normalized spectral shape",
             title=f"Held-out spectra, mean ± SD over {len(subject_curves)} subjects")
    axis.legend()
    return figure


def spectra_by_region(analysis):
    """Misfit of every region at every frequency for both models, and its change."""
    analytical, learned = (1000 * analysis["region_misfit"][model] for model in ("analytical", "learned"))
    change = learned - analytical
    top = np.percentile(np.stack([analytical, learned]), 99.5)
    limit = np.percentile(np.abs(change), 99.5)
    figure, (axes,) = new_figure(1, 3, 3.5, 4.6, sharey=True)
    figure.suptitle(f"Where the held-out misfit is: {analysis['name']}", fontsize=10)
    for axis, title, values, options in (
        (axes[0], "Analytical", analytical, {"cmap": "Blues", "vmin": 0, "vmax": top}),
        (axes[1], "Learned", learned, {"cmap": "Blues", "vmin": 0, "vmax": top}),
        (axes[2], "Learned − analytical", change, {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}),
    ):
        image = axis.pcolormesh(analysis["hz"], np.arange(len(values)), values, shading="nearest", **options)
        axis.set(title=title, xlabel="Frequency (Hz)")
        axis.grid(False)
        label = "Change × 1000 (red: worse)" if values is change else "Share of 1 − r, × 1000"
        figure.colorbar(image, ax=axis, location="bottom", label=label, extend="both" if values is change else "max")
    axes[0].set_ylabel("Region (row of the MEG data)")
    axes[0].invert_yaxis()
    return figure


def learned_filters(analysis):
    """Magnitude and phase of each learned slot next to the analytical kernel."""
    slots = analysis["filters"]
    figure, axes = new_figure(len(slots), 2, 4.4, 3.0, sharex=True)
    figure.suptitle(f"Held-out filters: {analysis['name']}", fontsize=10)
    for (slot, values), (magnitude, phase) in zip(slots.items(), axes):
        for label, key, style in (("Analytical (subject's τe)", "analytical", ANALYTICAL),
                                  ("Learned", "learned", {"color": LABEL_COLORS[0]})):
            shape = filter_shape(values[key], values["analytical"])
            magnitude.fill_between(values["hz"], shape["magnitude"] - shape["sd"], shape["magnitude"] + shape["sd"],
                                   color=style["color"], alpha=0.15, linewidth=0)
            magnitude.plot(values["hz"], shape["magnitude"], label=label, **style)
            phase.plot(values["hz"], shape["phase"], **style)
        magnitude.set(title=f"{slot.capitalize()} filter: magnitude, mean ± SD", ylabel="|Fe|", ylim=(0, None))
        phase.set(title=f"{slot.capitalize()} filter: phase of the mean", ylabel="Phase (rad)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    for axis in axes[-1]:
        axis.set_xlabel("Frequency (Hz)")
    return figure


def training_curves(analysis):
    """Smoothed training loss of every fold; folds that ended above their lowest loss are coloured."""
    jumps = analysis["loss_rise"] > JUMP
    figure, ((axis,),) = new_figure(1, 1, 6.6, 3.9)
    for losses, final, jumped in sorted(zip(analysis["losses"], analysis["final_losses"], jumps),
                                        key=lambda fold: fold[2]):
        color = LABEL_COLORS[0] if jumped else "#B5B5B5"
        axis.plot(np.arange(1, len(losses) + 1), losses, linewidth=0.9, color=color, alpha=0.8)
        axis.scatter(len(losses), final, color=color, s=14, zorder=3)
    handles = [Line2D([], [], color="#B5B5B5", marker=".", label="One fold")]
    if any(jumps):
        handles.append(Line2D([], [], color=LABEL_COLORS[0], marker=".", label=(
            f"Ends over {JUMP:.0%} above its lowest loss ({sum(jumps)}/{len(jumps)})")))
    if len({len(losses) for losses in analysis["losses"]}) == 1:
        axis.plot(np.arange(1, len(losses) + 1), np.mean(analysis["losses"], axis=0), color="black")
        handles.append(Line2D([], [], color="black", label="Mean"))
    # The first epochs fall steeply; scale the axis to the rest of the training.
    settled = np.concatenate([losses[len(losses) // 50:] for losses in analysis["losses"]]
                             + [analysis["final_losses"]])
    margin = 0.05 * np.ptp(settled) or 0.01
    axis.set(ylim=(settled.min() - margin, settled.max() + margin), xlabel="Epoch",
             ylabel="Training loss (1 − r)", title=analysis["name"])
    figure.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return figure


# Comparisons


def comparison_scores(panels):
    """Every subject's gain over the analytical model, with the mean of each run."""
    labels = list(panels[0][1])
    figure, axes = panel_grid(panels, 0.9 + 0.75 * len(labels), 3.0, sharey=True)
    for axis, (name, runs) in zip(axes, panels):
        for x, (label, analysis) in enumerate(runs.items()):
            gain = analysis["scores"]["learned"] - analysis["scores"]["analytical"]
            # Spread the points over a fixed width so that equal gains stay visible.
            offsets = 0.22 * np.sin(np.arange(len(gain)) * 2.4)
            axis.scatter(x + offsets, gain, s=9, color=LABEL_COLORS[x], alpha=0.55, linewidth=0)
            axis.plot([x - 0.3, x + 0.3], [gain.mean()] * 2, color="black", linewidth=2)
            axis.annotate(f"{gain.mean():+.4f}", (x, 1), xycoords=("data", "axes fraction"),
                          ha="center", va="top", fontsize=8)
        axis.axhline(0, color=ANALYTICAL["color"], linewidth=1.2, linestyle="--")
        axis.set(title=name, xticks=range(len(labels)), xlim=(-0.6, len(labels) - 0.4))
        axis.set_xticklabels([textwrap.fill(label, 11) for label in labels])
        axis.margins(y=0.12)
    figure.supylabel("Held-out r − analytical r", fontsize=9)
    figure.suptitle("Gain by subject (points) and mean (bar, number)", fontsize=10)
    return figure


def comparison_spectra(panels):
    """Mean spectral shapes over the full range, and enlarged above 25 Hz."""
    figure, axes = new_figure(len(panels), 2, 4.4, 2.3)
    for (name, runs), (full, high) in zip(panels, axes):
        first = next(iter(runs.values()))
        hz, above = first["hz"], first["hz"] > HIGH_HZ - 1
        curves = [(first["curves"]["observed"], OBSERVED), (first["curves"]["analytical"], ANALYTICAL)]
        curves += [(analysis["curves"]["learned"], {"color": color})
                   for analysis, color in zip(runs.values(), LABEL_COLORS)]
        for values, style in curves:
            mean = values.mean(axis=0)
            full.plot(hz, mean, **style)
            high.plot(hz[above], mean[above], **style)
        full.set(title=name, ylabel="Spectral shape")
        high.set(title=f"{name}, above {HIGH_HZ} Hz")
    for axis in axes[-1]:
        axis.set_xlabel("Frequency (Hz)")
    add_legend(figure, panels, observed=True)
    return figure


def comparison_misfit(panels):
    """Change in misfit from the analytical model at each frequency."""
    figure, axes = panel_grid(panels, 3.5, 2.7, sharey=True)
    for axis, (name, runs) in zip(axes, panels):
        for analysis, color in zip(runs.values(), LABEL_COLORS):
            change = (analysis["misfit"]["learned"] - analysis["misfit"]["analytical"]).mean(axis=0)
            axis.plot(analysis["hz"], 1000 * change, color=color)
        axis.axhline(0, **ANALYTICAL)
        mark_bands(axis, analysis["hz"])
        axis.set(title=name, xlabel="Frequency (Hz)")
        if axis.get_subplotspec().is_first_col():
            axis.set_ylabel("Change in misfit × 1000")
    add_legend(figure, panels)
    return figure


def comparison_filters(panels):
    """Mean magnitude (log scale) and phase of the compared filters in each learned slot."""
    slots = [slot for slot in ("graph", "local")
             if any(slot in analysis["filters"] for _, runs in panels for analysis in runs.values())]
    width, height = (3.3, 2.3) if len(panels) <= 5 else (2.8, 1.6)
    figure, axes = new_figure(len(panels), 2 * len(slots), width, height, sharex=True, sharey="col")
    for (name, runs), row in zip(panels, axes):
        for slot, magnitude, phase in zip(slots, row[::2], row[1::2]):
            curves = [(analysis["filters"][slot], "learned", {"color": color})
                      for analysis, color in zip(runs.values(), LABEL_COLORS) if slot in analysis["filters"]]
            if curves:
                curves.insert(0, (curves[0][0], "analytical", ANALYTICAL))
            for values, key, style in curves:
                shape = filter_shape(values[key], values["analytical"])
                magnitude.plot(values["hz"], shape["magnitude"], **style)
                phase.plot(values["hz"], shape["phase"], **style)
            magnitude.set(title=f"{name}: {slot} |Fe|", yscale="log")
            magnitude.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 10, 30]))
            magnitude.yaxis.set_major_formatter("{x:g}")
            magnitude.yaxis.set_minor_locator(NullLocator())
            phase.set(title=f"{name}: {slot} phase")
    for axis in axes[-1]:
        axis.set_xlabel("Frequency (Hz)")
    add_legend(figure, panels)
    return figure


def panel_grid(panels, width, height, **options):
    """Lay out one panel per comparison row, three to a line above five rows."""
    n_columns = len(panels) if len(panels) <= 5 else 3 if len(panels) in (6, 9) else 4
    n_rows = -(-len(panels) // n_columns)
    figure, axes = new_figure(n_rows, n_columns, width, height, **options)
    for axis in axes.ravel()[len(panels):]:
        axis.set_visible(False)
    return figure, axes.ravel()


def mark_bands(axis, hz):
    """Shade every other frequency band and name each band along the top."""
    for index, (name, low, high) in enumerate(BANDS):
        high = min(high, hz[-1])
        if index % 2:
            axis.axvspan(low, high, color="#F2F2F2", zorder=0)
        axis.annotate({"delta": "δ", "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ"}[name],
                      ((low + high) / 2, 1), xycoords=("data", "axes fraction"), ha="center", va="top",
                      color="#777777")
    axis.set_xlim(hz[0], hz[-1])


def add_legend(figure, panels, observed=False):
    handles = [Line2D([], [], label="Observed MEG", **OBSERVED)] if observed else []
    handles.append(Line2D([], [], label="Analytical", **ANALYTICAL))
    handles += [Line2D([], [], color=color, label=label) for label, color in zip(panels[0][1], LABEL_COLORS)]
    longest = max(len(handle.get_label()) for handle in handles)
    fitting = int(figure.get_figwidth() / (0.6 + 0.07 * longest))  # inches per entry
    figure.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), fitting))
