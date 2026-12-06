# Results

Saved runs, grouped by filter family. Every fixed run uses leave-one-subject-out
cross-validation (LOOCV) over the same 36 subjects, seed 7, Adam, CPU float64,
and learns only the graph filter (`Fe_graph`); the local filter stays analytical.
The analytical filter's mean held-out correlation is 0.852393 in every run.
Correlations measure spectral shape, not absolute power.

Everything here is tracked in Git except model checkpoints and the cohort
caches in `caches/` (each cache is over GitHub's 100 MB file limit; rebuild one
with `generate_training_data`).

## Layout

| Folder | Contents |
| --- | --- |
| `caches/` | Shared cohort caches, one per forward-model version |
| `mlp/sweep/` | Frequency-only MLP runs (old IDs `basic_mlp_0`–`19`) |
| `mlp/tau_e/` | The eight best sweep settings with `tau_e` as an extra input |
| `mlp/nested_5fold/` | Five-fold nested cross-validation over six sweep settings |
| `gamma/cohort_tau/` | Gamma filter, cohort-shared τ learned |
| `gamma/cohort_tau_gain/` | Gamma filter, cohort-shared τ and gain learned |
| `gamma/generalized/` | Gamma filter, τ, gain and shape learned |
| `per_bin/` | One free complex value per frequency bin |
| `analysis/` | Cross-run rankings, comparison snapshots, and the band-error breakdown (`band_error/`) |
| `runs.csv` | One row per run (with its old ID), written by `python -m spectrome.learning.analysis.index` |

Each gamma and per-bin folder holds one run per learning rate (`lr1e-3`,
`lr1e-2`). MLP runs are named `h<widths>_<activation>_e<epochs>_lr<rate>`, so
`h128x5` means five hidden layers of 128 units.

A run folder holds `config.json` (settings, provenance and summary scores),
`results.pt`, `checkpoints/`, `tables/`, `figures/`, `summary.md` and
`training.log`. Runs do not copy their cache: `config.json` names the shared
cache (`cache_path`) and pins it by sha256 (`cache_sha256`).

| Cache | Runs | Note |
| --- | --- | --- |
| `cohort_v0.pt` | `mlp/sweep/h8_tanh_e100_lr1e-3` (old run 0) | Same tensors as v1; older forward-model hash |
| `cohort_v1.pt` | All other MLP runs | |
| `cohort_v2.pt` | Gamma and per-bin runs | Forward hash covers the gamma kernel |

## All runs

Regenerate this table with `python -m spectrome.learning.analysis.index`.
"Improved" counts subjects whose held-out r beat the analytical filter.

<!-- runs:start -->
| Run | Old ID | Filter | Layers | Epochs | LR | Mean r | Gain vs. analytical | Improved |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mlp/sweep/h8_tanh_e100_lr1e-3` | basic_mlp_0 | MLP | [8] tanh | 100 | 0.001 | 0.816314 | -0.036079 | 4/36 |
| `mlp/sweep/h8_sigmoid_e100_lr1e-3` | basic_mlp_1 | MLP | [8] sigmoid | 100 | 0.001 | 0.816956 | -0.035438 | 4/36 |
| `mlp/sweep/h8_tanh_e500_lr1e-3` | basic_mlp_2 | MLP | [8] tanh | 500 | 0.001 | 0.851140 | -0.001254 | 20/36 |
| `mlp/sweep/h8_sigmoid_e500_lr1e-3` | basic_mlp_3 | MLP | [8] sigmoid | 500 | 0.001 | 0.835533 | -0.016860 | 16/36 |
| `mlp/sweep/h32_tanh_e100_lr1e-3` | basic_mlp_4 | MLP | [32] tanh | 100 | 0.001 | 0.837671 | -0.014723 | 16/36 |
| `mlp/sweep/h32_sigmoid_e100_lr1e-3` | basic_mlp_5 | MLP | [32] sigmoid | 100 | 0.001 | 0.827987 | -0.024407 | 15/36 |
| `mlp/sweep/h32_tanh_e500_lr1e-3` | basic_mlp_6 | MLP | [32] tanh | 500 | 0.001 | 0.856241 | +0.003848 | 25/36 |
| `mlp/sweep/h32_sigmoid_e500_lr1e-3` | basic_mlp_7 | MLP | [32] sigmoid | 500 | 0.001 | 0.830316 | -0.022078 | 15/36 |
| `mlp/sweep/h32x2_tanh_e100_lr1e-3` | basic_mlp_8 | MLP | [32, 32] tanh | 100 | 0.001 | 0.837079 | -0.015314 | 16/36 |
| `mlp/sweep/h32x2_sigmoid_e100_lr1e-3` | basic_mlp_9 | MLP | [32, 32] sigmoid | 100 | 0.001 | 0.827650 | -0.024744 | 15/36 |
| `mlp/sweep/h32x2_tanh_e500_lr1e-3` | basic_mlp_10 | MLP | [32, 32] tanh | 500 | 0.001 | 0.851131 | -0.001263 | 20/36 |
| `mlp/sweep/h32x2_sigmoid_e500_lr1e-3` | basic_mlp_11 | MLP | [32, 32] sigmoid | 500 | 0.001 | 0.837679 | -0.014714 | 16/36 |
| `mlp/sweep/h128x5_tanh_e5000_lr1e-3` | basic_mlp_12 | MLP | [128, 128, 128, 128, 128] tanh | 5000 | 0.001 | 0.860516 | +0.008123 | 27/36 |
| `mlp/sweep/h128x5_tanh_e5000_lr3e-4` | basic_mlp_13 | MLP | [128, 128, 128, 128, 128] tanh | 5000 | 0.0003 | 0.862011 | +0.009617 | 31/36 |
| `mlp/sweep/h32_tanh_e5000_lr3e-4` | basic_mlp_14 | MLP | [32] tanh | 5000 | 0.0003 | 0.857671 | +0.005278 | 26/36 |
| `mlp/sweep/h32x2_tanh_e5000_lr3e-4` | basic_mlp_15 | MLP | [32, 32] tanh | 5000 | 0.0003 | 0.859865 | +0.007472 | 29/36 |
| `mlp/sweep/h256x5_tanh_e5000_lr3e-4` | basic_mlp_16 | MLP | [256, 256, 256, 256, 256] tanh | 5000 | 0.0003 | 0.859295 | +0.006902 | 31/36 |
| `mlp/sweep/h128x7_tanh_e5000_lr3e-4` | basic_mlp_17 | MLP | [128, 128, 128, 128, 128, 128, 128] tanh | 5000 | 0.0003 | 0.857271 | +0.004878 | 27/36 |
| `mlp/sweep/h128x3_tanh_e5000_lr3e-4` | basic_mlp_18 | MLP | [128, 128, 128] tanh | 5000 | 0.0003 | 0.862559 | +0.010165 | 32/36 |
| `mlp/sweep/h64x5_tanh_e5000_lr3e-4` | basic_mlp_19 | MLP | [64, 64, 64, 64, 64] tanh | 5000 | 0.0003 | 0.862428 | +0.010035 | 32/36 |
| `mlp/tau_e/h128x5_tanh_e5000_lr1e-3` | basic_mlp_12_tau_e | MLP | [128, 128, 128, 128, 128] tanh + τe input | 5000 | 0.001 | 0.864695 | +0.012301 | 31/36 |
| `mlp/tau_e/h128x5_tanh_e5000_lr3e-4` | basic_mlp_13_tau_e | MLP | [128, 128, 128, 128, 128] tanh + τe input | 5000 | 0.0003 | 0.866978 | +0.014585 | 33/36 |
| `mlp/tau_e/h32_tanh_e5000_lr3e-4` | basic_mlp_14_tau_e | MLP | [32] tanh + τe input | 5000 | 0.0003 | 0.860710 | +0.008317 | 28/36 |
| `mlp/tau_e/h32x2_tanh_e5000_lr3e-4` | basic_mlp_15_tau_e | MLP | [32, 32] tanh + τe input | 5000 | 0.0003 | 0.863121 | +0.010728 | 31/36 |
| `mlp/tau_e/h256x5_tanh_e5000_lr3e-4` | basic_mlp_16_tau_e | MLP | [256, 256, 256, 256, 256] tanh + τe input | 5000 | 0.0003 | 0.864248 | +0.011854 | 33/36 |
| `mlp/tau_e/h128x7_tanh_e5000_lr3e-4` | basic_mlp_17_tau_e | MLP | [128, 128, 128, 128, 128, 128, 128] tanh + τe input | 5000 | 0.0003 | 0.864598 | +0.012205 | 33/36 |
| `mlp/tau_e/h128x3_tanh_e5000_lr3e-4` | basic_mlp_18_tau_e | MLP | [128, 128, 128] tanh + τe input | 5000 | 0.0003 | 0.866228 | +0.013835 | 33/36 |
| `mlp/tau_e/h64x5_tanh_e5000_lr3e-4` | basic_mlp_19_tau_e | MLP | [64, 64, 64, 64, 64] tanh + τe input | 5000 | 0.0003 | 0.867290 | +0.014897 | 34/36 |
| `mlp/nested_5fold` | nested_fivefold_six_20261024_v1 | MLP (selected) | six candidates |  |  | 0.862390 | +0.009996 |  |
| `gamma/cohort_tau/lr1e-3` | filter_ladder_r2a_lr1e-3 | Gamma (τ) |  | 5000 | 0.001 | 0.840400 | -0.011993 | 17/36 |
| `gamma/cohort_tau/lr1e-2` | filter_ladder_r2a_lr1e-2 | Gamma (τ) |  | 5000 | 0.01 | 0.847303 | -0.005091 | 16/36 |
| `gamma/cohort_tau_gain/lr1e-3` | filter_ladder_r2b_lr1e-3 | Gamma (τ, gain) |  | 5000 | 0.001 | 0.853501 | +0.001108 | 24/36 |
| `gamma/cohort_tau_gain/lr1e-2` | filter_ladder_r2b_lr1e-2 | Gamma (τ, gain) |  | 5000 | 0.01 | 0.853501 | +0.001108 | 24/36 |
| `gamma/generalized/lr1e-3` | filter_ladder_r3_lr1e-3 | Gamma (τ, gain, shape) |  | 5000 | 0.001 | 0.853437 | +0.001044 | 22/36 |
| `gamma/generalized/lr1e-2` | filter_ladder_r3_lr1e-2 | Gamma (τ, gain, shape) |  | 5000 | 0.01 | 0.853429 | +0.001036 | 22/36 |
| `per_bin/lr1e-3` | filter_ladder_r4_lr1e-3 | Per-bin |  | 5000 | 0.001 | 0.862250 | +0.009856 | 31/36 |
| `per_bin/lr1e-2` | filter_ladder_r4_lr1e-2 | Per-bin |  | 5000 | 0.01 | 0.865318 | +0.012924 | 32/36 |
<!-- runs:end -->

## Findings

**MLP sweep.** Short or narrow fits underperform the analytical filter. The
5000-epoch runs beat it by 0.005 to 0.010 in mean r. The best are
`h128x3_tanh_e5000_lr3e-4` (0.862559, 32/36 improved) and
`h64x5_tanh_e5000_lr3e-4` (0.862428, 32/36).

**τe input.** Adding each subject's `tau_e` as an input raised mean r in all
eight paired settings, by 0.003 to 0.007. The best is
`mlp/tau_e/h64x5_tanh_e5000_lr3e-4` (0.867290, 34/36 improved). The eight
settings were chosen as the best frequency-only runs on this cohort, and
`tau_e` is itself fitted to each subject's MEG, so it may carry subject
information beyond the structural model. The comparison is exploratory.

**Nested evaluation.** Five outer and five inner folds over six predeclared
settings. The selected MLP reached a mean outer held-out r of 0.862390 against
0.852393 for the analytical filter (difference 0.009996). The procedure chose
`h128x5_tanh_e5000_lr1e-3` (old run 12) for 22 outer subjects and
`h128x5_tanh_e5000_lr3e-4` (old run 13) for 14. The paired Fisher-z test gave
*t*(35) = 4.132, unadjusted *p* = 0.000213.

**Filter ladder.** Learning only a cohort-shared gamma τ lowers mean r
(−0.012 at lr 1e-3, −0.005 at lr 1e-2). Adding the gain brings it level with
the analytical filter (+0.001, 24/36 improved, identical at both rates), and
also learning the shape adds nothing (+0.001). The per-bin filter, with one
free complex value per frequency, gains +0.013 at lr 1e-2 (0.865318, 32/36)
and +0.010 at lr 1e-3, comparable to the best frequency-only MLP (0.862559).
Interpretation: a smooth three-parameter gamma shape does not capture what the
flexible filters learn on this cohort. The ladder has no paired Fisher-z tests
yet; both learning rates are reported for every rung, with no choice between
them.

`analysis/band_error/` splits each run's held-out misfit (1 − r) by frequency
band (see its `summary.md`). In the analytical fit the gamma band (30–45 Hz)
holds 17% of the misfit with 35% of the frequency bins. The MLPs improve beta
most and leave gamma slightly worse; the per-bin filter improves every band,
gamma included (33–34 of 36 subjects). Descriptive only, no significance tests.

## Scope

These are exploratory results. Model choices used this cohort, each run uses
one seed, LOOCV training sets overlap, and the fitted SGM parameters come from
MEG, so none of this establishes independent performance, robustness to
initialization, structure-only prediction or absolute-power calibration.
`analysis/loocv-vs-analytical/ranking.csv` and snapshot `2026-11-15-runs-0-19`
predate the folder reorganization and name runs by their old IDs.
