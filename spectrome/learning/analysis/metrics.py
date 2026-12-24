"""Every calculation behind the reports: arrays in, numbers out, no files or plots.

A ``run`` is what ``records.load_run`` returns. Arrays start with the subject
axis, in cohort order. S is subjects, R regions and F frequencies.

One quantity underlies all of it. For one region let ``x`` and ``y`` be the
predicted and measured spectra after the loss transform, each scaled to unit
norm (their *spectral shapes*). Then::

    r = sum_f x_f y_f    and    1 - r = sum_f (x_f - y_f)^2 / 2

so each term of the second sum is that frequency's exact share of the misfit.
"""

import math

import numpy as np
from scipy import stats
from scipy.fft import dct
from scipy.ndimage import median_filter
import torch

from spectrome.filters import gamma_kernel

from ..spectra import transform_spectra

BANDS = (("delta", 2, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, math.inf))
HIGH_HZ = 25
END_BINS = 2  # the five-bin smoothing pads the last two bins with zeros
JUMP = 0.01
HARMONIC_CAP = 8  # the largest K of the positional encoding


# Scores


def held_out(run):
    """Return one held-out record per subject, in cohort order."""
    rows = {row["subject_id"]: row for fold in run["folds"] for row in fold["held_out"]}
    return [rows[subject_id] for subject_id in run["subjects"]]


def spectral_shapes(run):
    """Return the unit-norm ``observed``, ``analytical`` and ``learned`` shapes [S, R, F]."""
    rows = held_out(run)
    return {
        "observed": torch.stack([unit_shape(subject["empirical_meg"]) for subject in run["subjects"].values()]),
        "analytical": torch.stack([unit_shape(row["analytical_prediction"]) for row in rows]),
        "learned": torch.stack([unit_shape(row["learned_prediction"]) for row in rows]),
    }


def unit_shape(spectra):
    transformed = transform_spectra(spectra)
    return transformed / transformed.norm(dim=-1, keepdim=True)


def region_scores(shapes):
    """Return each region's held-out r [S, R] for both models."""
    return {model: (shapes[model] * shapes["observed"]).sum(dim=-1) for model in ("analytical", "learned")}


def subject_scores(run, regional):
    """Average the regions and require the scores that the run saved.

    This catches predictions, targets or a transform that do not line up.
    """
    scores = {model: np.array([subject.mean().item() for subject in values])
              for model, values in regional.items()}
    for model, values in scores.items():
        saved = [row[f"{model}_correlation"] for row in held_out(run)]
        if not np.allclose(values, saved, atol=1e-10, rtol=0):
            raise ValueError(f"{run['id']}: recomputed {model} scores differ from the saved scores")
    return scores


def paired_difference(left, right, keep=None):
    """Describe ``left - right`` over subjects; ``keep`` selects some of them."""
    difference = np.asarray(left) - np.asarray(right)
    if keep is not None:
        difference = difference[keep]
    return {"n": len(difference), "mean": difference.mean(), "median": np.median(difference),
            "sd": difference.std(ddof=1), "n_higher": int((difference > 0).sum())}


def training_gain(run):
    """Return the mean training r above the analytical model, or None if it was not saved."""
    folds = run["results"].get("folds", [])
    if not folds or "learned_training_correlation" not in folds[0]:
        return None
    return np.mean([fold["learned_training_correlation"] - fold["analytical_training_correlation"]
                    for fold in folds])


def smoothed_loss(history):
    """Return a fold's training loss as a running median over 1% of its epochs."""
    losses = [step["train_loss_before_step"] for step in history]
    return median_filter(losses, size=len(losses) // 100 // 2 * 2 + 1, mode="nearest")


def loss_rise(folds):
    """Return how far each fold ended above its lowest recorded loss, as a fraction."""
    return np.array([fold["final_loss"] / min(step["train_loss_before_step"] for step in fold["history"]) - 1
                     for fold in folds])


def jump_folds(run):
    """Mark the subjects [S] whose fold ended more than 1% above its lowest loss."""
    jumped = {row["subject_id"]: rise > JUMP for fold, rise in zip(run["folds"], loss_rise(run["folds"]))
              for row in fold["held_out"]}
    return np.array([jumped[subject_id] for subject_id in run["subjects"]])


# Misfit by frequency


def frequency_misfit(shapes):
    """Split each subject's 1 - r over the frequencies [S, F], averaged over regions."""
    return {model: (0.5 * (shapes[model] - shapes["observed"]) ** 2).mean(dim=1).numpy()
            for model in ("analytical", "learned")}


def region_misfit(shapes):
    """Split 1 - r over regions and frequencies [R, F], averaged over subjects."""
    return {model: (0.5 * (shapes[model] - shapes["observed"]) ** 2).mean(dim=0).numpy()
            for model in ("analytical", "learned")}


def band_masks(frequencies_hz):
    """Return the bins of each band and of the range above 25 Hz; edges go to the higher band."""
    hz = np.asarray(frequencies_hz)
    masks = {name: (low <= hz) & (hz < high) for name, low, high in BANDS}
    masks["above 25 Hz"] = hz > HIGH_HZ
    masks["above 25 Hz, no end bins"] = masks["above 25 Hz"] & (np.arange(len(hz)) < len(hz) - END_BINS)
    return masks


def band_misfit(misfit, frequencies_hz):
    """Sum the misfit within each band and compare the learned with the analytical model."""
    rows = []
    for band, mask in band_masks(frequencies_hz).items():
        analytical, learned = (misfit[model][:, mask].sum(axis=1) for model in ("analytical", "learned"))
        change = learned - analytical
        rows.append({"band": band, "n_bins": int(mask.sum()), "analytical_misfit": analytical.mean(),
                     "learned_misfit": learned.mean(), "change": change.mean(), "change_sd": change.std(ddof=1),
                     "n_improved": int((change < 0).sum()), "n_subjects": len(change)})
    return rows


# Filters


def filter_values(run, slot):
    """Return one slot's held-out filters and the analytical kernels, both [S, F].

    An MLP uses its dense 0.1 Hz curve. Other filters use the fitted bins, and
    a per-bin filter has values nowhere else. Return None for an analytical slot.
    """
    if held_out(run)[0][f"Fe_{slot}"] is None:
        return None
    dense = {}
    for fold in run["folds"]:
        if fold["dense_filter"] and f"Fe_{slot}" in fold["dense_filter"]:
            hz = fold["dense_filter"]["frequencies_hz"]
            dense.update(fold["dense_filter"][f"Fe_{slot}"])
    if dense:
        learned = [dense[subject_id] for subject_id in run["subjects"]]
    else:
        hz = run["frequencies_hz"]
        learned = [row[f"Fe_{slot}"] for row in held_out(run)]
    analytical = [analytical_filter(subject, hz) for subject in run["subjects"].values()]
    return {"hz": hz.numpy(), "learned": torch.stack(learned).numpy(),
            "analytical": torch.stack(analytical).numpy()}


def analytical_filter(subject, frequencies_hz):
    """The subject's shape-2 gamma kernel, the control for either slot."""
    return gamma_kernel(2 * torch.pi * frequencies_hz, 2, subject["parameters"]["tau_e"])


def filter_shape(values, analytical):
    """Summarize filters [S, F]: mean and SD of the magnitude, and phase of the mean response.

    A phase is defined only up to whole turns. The curve is unwrapped over
    frequency, then moved by the whole turns that bring it closest to the
    phase of the ``analytical`` kernels on average.
    """
    magnitude = np.abs(values)
    phase, reference = (np.unwrap(np.angle(kernels.mean(axis=0))) for kernels in (values, analytical))
    turns = np.round((reference - phase).mean() / (2 * np.pi))
    return {"magnitude": magnitude.mean(axis=0), "sd": magnitude.std(axis=0, ddof=1),
            "phase": phase + 2 * np.pi * turns}


def harmonic_energy(values):
    """Return each non-constant cosine mode's share of the filter energy [..., F - 1].

    DCT-I gives cosine modes over the interval from the first to the last
    frequency, with half weight on the two end points. The energy of a complex
    filter sums its real and imaginary parts. A constant filter gives zeros.
    """
    samples = np.array(values, dtype=np.complex128)
    samples[..., [0, -1]] /= np.sqrt(2)
    energy = np.abs(dct(samples, axis=-1, type=1, norm="ortho")) ** 2
    varying = energy[..., 1:]
    total = varying.sum(axis=-1, keepdims=True)
    is_constant = total <= np.finfo(float).eps ** 2 * energy.sum(axis=-1, keepdims=True)
    return np.divide(varying, total, out=np.zeros_like(varying), where=~is_constant)


def energy_above_cap(run, slot):
    """Share of filter energy above cosine mode 8 on the fitted bins [S].

    ``change`` is the same share for the learned filter minus the analytical one.
    """
    learned = torch.stack([row[f"Fe_{slot}"] for row in held_out(run)]).numpy()
    analytical = torch.stack([analytical_filter(subject, run["frequencies_hz"])
                              for subject in run["subjects"].values()]).numpy()
    return {name: harmonic_energy(values)[:, HARMONIC_CAP:].sum(axis=1) for name, values in (
        ("learned", learned), ("analytical", analytical), ("change", learned - analytical))}


# Reference curves


def reference_curves(shapes, frequencies_hz):
    """Score simple curves that need no model next to the two models of one run.

    A curve from the other 35 subjects is a held-out prediction. The subject's
    own mean curve is not: it is a ceiling for any model that predicts the same
    spectrum in every region.
    """
    observed, analytical, learned = (shapes[key] for key in ("observed", "analytical", "learned"))
    n_subjects = len(observed)
    other_subjects = (observed.sum(dim=0, keepdim=True) - observed) / (n_subjects - 1)

    def one_curve(values):
        return values.mean(dim=1, keepdim=True).expand_as(observed)

    curves = {
        "Analytical": analytical,
        "Learned": learned,
        "Analytical, regions averaged": one_curve(analytical),
        "Learned, regions averaged": one_curve(learned),
        "Mean of the other subjects": one_curve(other_subjects),
        "Mean of the other subjects, per region": other_subjects,
        "Subject's own mean (in-sample)": one_curve(observed),
    }
    high = np.asarray(frequencies_hz) > HIGH_HZ
    baseline = (analytical * observed).sum(dim=-1).mean(dim=1)
    rows = []
    for name, values in curves.items():
        centred = values - values.mean(dim=-1, keepdim=True)
        curve = centred / centred.norm(dim=-1, keepdim=True)
        r = (curve * observed).sum(dim=-1).mean(dim=1)
        misfit = 0.5 * (curve - observed) ** 2
        rows.append({
            "curve": name, "mean_r": r.mean().item(),
            "misfit_above_25hz": misfit[..., high].sum(dim=-1).mean().item(),
            "n_better_than_analytical": int((r > baseline + 1e-12).sum()), "n_subjects": n_subjects,
            "regional_pattern_r": regional_pattern(values, observed),
        })
    return rows


def regional_pattern(values, observed):
    """Correlate how regions differ from the subject's mean curve, averaged over subjects.

    Return None for a curve that is the same in every region.
    """
    predicted, measured = (item - item.mean(dim=1, keepdim=True) for item in (values, observed))
    if torch.allclose(predicted, torch.zeros_like(predicted), atol=1e-12):
        return None
    r = (predicted * measured).sum(dim=(1, 2)) / (predicted.norm(dim=(1, 2)) * measured.norm(dim=(1, 2)))
    return r.mean().item()


# Statistics


def paired_fisher_z(left, right):
    """Two-sided paired t-test on Fisher z values of per-subject correlations.

    Cross-validation training sets overlap, so the p-value is exploratory. The
    confidence interval is on the z scale and is not adjusted.
    """
    left_z, right_z = np.arctanh(left), np.arctanh(right)
    difference = left_z - right_z
    if not np.isfinite(difference).all() or np.ptp(difference) == 0:
        raise ValueError("Fisher z needs correlations inside (-1, 1) and differences that vary")
    n = len(difference)
    test = stats.ttest_rel(left_z, right_z)
    mean, sd = float(difference.mean()), float(difference.std(ddof=1))
    margin = float(stats.t.ppf(0.975, n - 1)) * float(sd / math.sqrt(n))
    return {"n": n, "df": n - 1, "t": float(test.statistic), "p": float(test.pvalue),
            "mean_z": mean, "sd_z": sd, "se_z": float(sd / math.sqrt(n)),
            "ci95_low_z": mean - margin, "ci95_high_z": mean + margin}


def bonferroni(p_values):
    """Adjust the p-values of one family of tests, declared before looking at the results."""
    return [min(1.0, len(p_values) * p) for p in p_values]
