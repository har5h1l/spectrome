# Spectrome results

[Run index](runs.csv) · [Historical migration receipt](migration_receipt.csv) · [Learning guide](../spectrome/learning/README.md)

| Experiment | Question | Groups |
| --- | --- | --- |
| [Graph MLP](graph_mlp/README.md) | How does a learned graph filter compare with the analytical graph kernel? | Sweep, τe input, nested CV, six configured graph-only PE runs |
| [Analytical baselines](analytical_baselines/README.md) | How much do parametric relaxations and free complex values help? | Gamma ladder and per-bin |
| Joint filters ([configuration](../configs/joint_filters.toml)) | How do shared and separate learned graph and local filters compare? | 18 configured shared and separate MLP runs |

The size panel uses **small** = 1 × 32, **medium** = 3 × 128 and
**large** = 5 × 128. Each fold uses the hash-pinned local cache at
`caches/cohort.pt`. Fitted weights are stored in the run directory and
ignored by Git. The migration receipt maps each original run to its
canonical ID and records its verification outcome. Original training
provenance is available in each migrated `config.json`.

Across the 36 subjects, the analytical mean held-out correlation is
0.852393. Results are conditional on MEG-fitted subject parameters.
[Band-error analysis](analysis/band_error/summary.md) compares saved
predictions from both experiments. [Filter-shape analysis](analysis/filter_shape/summary.md)
compares the graph responses and measures the per-bin energy above mode 8.
The dated comparison snapshot and
retrospective statistics retain the identifiers and hashes recorded when
they were generated.

<!-- runs:start -->
| Run | Filter | Layers | Epochs | LR | Mean r | Gain vs. analytical | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [`analytical_baselines/gamma/free_tau_gain_shape_lr1e-2`](analytical_baselines/gamma/free_tau_gain_shape_lr1e-2/summary.md) | Gamma (τ, gain, shape) |  | 5000 | 0.01 | 0.853429 | +0.001036 | 22/36 |
| [`analytical_baselines/gamma/free_tau_gain_shape_lr1e-3`](analytical_baselines/gamma/free_tau_gain_shape_lr1e-3/summary.md) | Gamma (τ, gain, shape) |  | 5000 | 0.001 | 0.853437 | +0.001044 | 22/36 |
| [`analytical_baselines/gamma/shared_tau_gain_lr1e-2`](analytical_baselines/gamma/shared_tau_gain_lr1e-2/summary.md) | Gamma (τ, gain) |  | 5000 | 0.01 | 0.853501 | +0.001108 | 24/36 |
| [`analytical_baselines/gamma/shared_tau_gain_lr1e-3`](analytical_baselines/gamma/shared_tau_gain_lr1e-3/summary.md) | Gamma (τ, gain) |  | 5000 | 0.001 | 0.853501 | +0.001108 | 24/36 |
| [`analytical_baselines/gamma/shared_tau_lr1e-2`](analytical_baselines/gamma/shared_tau_lr1e-2/summary.md) | Gamma (τ) |  | 5000 | 0.01 | 0.847303 | -0.005091 | 16/36 |
| [`analytical_baselines/gamma/shared_tau_lr1e-3`](analytical_baselines/gamma/shared_tau_lr1e-3/summary.md) | Gamma (τ) |  | 5000 | 0.001 | 0.840400 | -0.011993 | 17/36 |
| [`analytical_baselines/per_bin/lr1e-2`](analytical_baselines/per_bin/lr1e-2/summary.md) | Per-bin |  | 5000 | 0.01 | 0.865318 | +0.012924 | 32/36 |
| [`analytical_baselines/per_bin/lr1e-3`](analytical_baselines/per_bin/lr1e-3/summary.md) | Per-bin |  | 5000 | 0.001 | 0.862250 | +0.009856 | 31/36 |
| [`graph_mlp/nested_cv`](graph_mlp/nested_cv/summary.md) | MLP (selected) |  |  |  | 0.862390 | +0.009996 |  |
| [`graph_mlp/sweep/h128x3_tanh_e5000_lr3e-4`](graph_mlp/sweep/h128x3_tanh_e5000_lr3e-4/summary.md) | MLP | [128, 128, 128] | 5000 | 0.0003 | 0.862559 | +0.010165 | 32/36 |
| [`graph_mlp/sweep/h128x5_tanh_e5000_lr1e-3`](graph_mlp/sweep/h128x5_tanh_e5000_lr1e-3/summary.md) | MLP | [128, 128, 128, 128, 128] | 5000 | 0.001 | 0.860516 | +0.008123 | 27/36 |
| [`graph_mlp/sweep/h128x5_tanh_e5000_lr3e-4`](graph_mlp/sweep/h128x5_tanh_e5000_lr3e-4/summary.md) | MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.862011 | +0.009617 | 31/36 |
| [`graph_mlp/sweep/h128x7_tanh_e5000_lr3e-4`](graph_mlp/sweep/h128x7_tanh_e5000_lr3e-4/summary.md) | MLP | [128, 128, 128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.857271 | +0.004878 | 27/36 |
| [`graph_mlp/sweep/h256x5_tanh_e5000_lr3e-4`](graph_mlp/sweep/h256x5_tanh_e5000_lr3e-4/summary.md) | MLP | [256, 256, 256, 256, 256] | 5000 | 0.0003 | 0.859295 | +0.006902 | 31/36 |
| [`graph_mlp/sweep/h32_sigmoid_e100_lr1e-3`](graph_mlp/sweep/h32_sigmoid_e100_lr1e-3/summary.md) | MLP | [32] | 100 | 0.001 | 0.827987 | -0.024407 | 15/36 |
| [`graph_mlp/sweep/h32_sigmoid_e500_lr1e-3`](graph_mlp/sweep/h32_sigmoid_e500_lr1e-3/summary.md) | MLP | [32] | 500 | 0.001 | 0.830316 | -0.022078 | 15/36 |
| [`graph_mlp/sweep/h32_tanh_e100_lr1e-3`](graph_mlp/sweep/h32_tanh_e100_lr1e-3/summary.md) | MLP | [32] | 100 | 0.001 | 0.837671 | -0.014723 | 16/36 |
| [`graph_mlp/sweep/h32_tanh_e5000_lr3e-4`](graph_mlp/sweep/h32_tanh_e5000_lr3e-4/summary.md) | MLP | [32] | 5000 | 0.0003 | 0.857671 | +0.005278 | 26/36 |
| [`graph_mlp/sweep/h32_tanh_e500_lr1e-3`](graph_mlp/sweep/h32_tanh_e500_lr1e-3/summary.md) | MLP | [32] | 500 | 0.001 | 0.856241 | +0.003848 | 25/36 |
| [`graph_mlp/sweep/h32x2_sigmoid_e100_lr1e-3`](graph_mlp/sweep/h32x2_sigmoid_e100_lr1e-3/summary.md) | MLP | [32, 32] | 100 | 0.001 | 0.827650 | -0.024744 | 15/36 |
| [`graph_mlp/sweep/h32x2_sigmoid_e500_lr1e-3`](graph_mlp/sweep/h32x2_sigmoid_e500_lr1e-3/summary.md) | MLP | [32, 32] | 500 | 0.001 | 0.837679 | -0.014714 | 16/36 |
| [`graph_mlp/sweep/h32x2_tanh_e100_lr1e-3`](graph_mlp/sweep/h32x2_tanh_e100_lr1e-3/summary.md) | MLP | [32, 32] | 100 | 0.001 | 0.837079 | -0.015314 | 16/36 |
| [`graph_mlp/sweep/h32x2_tanh_e5000_lr3e-4`](graph_mlp/sweep/h32x2_tanh_e5000_lr3e-4/summary.md) | MLP | [32, 32] | 5000 | 0.0003 | 0.859865 | +0.007472 | 29/36 |
| [`graph_mlp/sweep/h32x2_tanh_e500_lr1e-3`](graph_mlp/sweep/h32x2_tanh_e500_lr1e-3/summary.md) | MLP | [32, 32] | 500 | 0.001 | 0.851131 | -0.001263 | 20/36 |
| [`graph_mlp/sweep/h64x5_tanh_e5000_lr3e-4`](graph_mlp/sweep/h64x5_tanh_e5000_lr3e-4/summary.md) | MLP | [64, 64, 64, 64, 64] | 5000 | 0.0003 | 0.862428 | +0.010035 | 32/36 |
| [`graph_mlp/sweep/h8_sigmoid_e100_lr1e-3`](graph_mlp/sweep/h8_sigmoid_e100_lr1e-3/summary.md) | MLP | [8] | 100 | 0.001 | 0.816956 | -0.035438 | 4/36 |
| [`graph_mlp/sweep/h8_sigmoid_e500_lr1e-3`](graph_mlp/sweep/h8_sigmoid_e500_lr1e-3/summary.md) | MLP | [8] | 500 | 0.001 | 0.835533 | -0.016860 | 16/36 |
| [`graph_mlp/sweep/h8_tanh_e100_lr1e-3`](graph_mlp/sweep/h8_tanh_e100_lr1e-3/summary.md) | MLP | [8] | 100 | 0.001 | 0.816314 | -0.036079 | 4/36 |
| [`graph_mlp/sweep/h8_tanh_e500_lr1e-3`](graph_mlp/sweep/h8_tanh_e500_lr1e-3/summary.md) | MLP | [8] | 500 | 0.001 | 0.851140 | -0.001254 | 20/36 |
| [`graph_mlp/tau_e/h128x3_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h128x3_tanh_e5000_lr3e-4/summary.md) | MLP | [128, 128, 128] | 5000 | 0.0003 | 0.866228 | +0.013835 | 33/36 |
| [`graph_mlp/tau_e/h128x5_tanh_e5000_lr1e-3`](graph_mlp/tau_e/h128x5_tanh_e5000_lr1e-3/summary.md) | MLP | [128, 128, 128, 128, 128] | 5000 | 0.001 | 0.864695 | +0.012301 | 31/36 |
| [`graph_mlp/tau_e/h128x5_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h128x5_tanh_e5000_lr3e-4/summary.md) | MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.866978 | +0.014585 | 33/36 |
| [`graph_mlp/tau_e/h128x7_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h128x7_tanh_e5000_lr3e-4/summary.md) | MLP | [128, 128, 128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.864598 | +0.012205 | 33/36 |
| [`graph_mlp/tau_e/h256x5_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h256x5_tanh_e5000_lr3e-4/summary.md) | MLP | [256, 256, 256, 256, 256] | 5000 | 0.0003 | 0.864248 | +0.011854 | 33/36 |
| [`graph_mlp/tau_e/h32_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h32_tanh_e5000_lr3e-4/summary.md) | MLP | [32] | 5000 | 0.0003 | 0.860710 | +0.008317 | 28/36 |
| [`graph_mlp/tau_e/h32x2_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h32x2_tanh_e5000_lr3e-4/summary.md) | MLP | [32, 32] | 5000 | 0.0003 | 0.863121 | +0.010728 | 31/36 |
| [`graph_mlp/tau_e/h64x5_tanh_e5000_lr3e-4`](graph_mlp/tau_e/h64x5_tanh_e5000_lr3e-4/summary.md) | MLP | [64, 64, 64, 64, 64] | 5000 | 0.0003 | 0.867290 | +0.014897 | 34/36 |
<!-- runs:end -->
