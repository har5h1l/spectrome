# Spectrome results

[Run index](runs.csv) · [Historical migration receipt](migration_receipt.csv) · [Learning guide](../spectrome/learning/README.md)

| Experiment | Question | Groups |
| --- | --- | --- |
| [Graph MLP](graph_mlp/README.md) | How does a learned graph filter compare with the analytical graph kernel? | Sweep, τe input, nested CV, six graph-only PE runs |
| [Analytical baselines](analytical_baselines/README.md) | How much do parametric relaxations and free complex values help? | Gamma ladder and per-bin |
| [Joint filters](joint_filters/README.md) | How do shared and separate learned graph and local filters compare? | 18 completed free-form MLP runs and 3 completed corrections |
| [Isolation](isolation/README.md) | What does each learned filter contribute alone? | 13 completed local-only and graph-only runs |

The size panel uses **small** = 1 × 32, **medium** = 3 × 128 and
**large** = 5 × 128. Each fold uses the hash-pinned local cache at
`caches/cohort.pt`. Fitted weights are stored in the run directory and
ignored by Git. The migration receipt maps each original run to its
canonical ID and records its verification outcome. Original training
provenance is available in each migrated `config.json`.

Across the 36 subjects, the analytical mean held-out correlation is
0.852393. Results are conditional on MEG-fitted subject parameters.
Each experiment has a `ranking.csv` of all its runs and one folder per
comparison under [`analysis/`](analysis/). A comparison folder holds a
generated `report.md` with its tables and figures:

| Comparison | Question |
| --- | --- |
| [`analytical_baselines/ladder`](analysis/analytical_baselines/ladder/report.md) | Does freeing the kernel's form help? |
| [`graph_mlp/size`](analysis/graph_mlp/size/report.md) | Does a larger graph MLP help? |
| [`graph_mlp/positional_encoding`](analysis/graph_mlp/positional_encoding/report.md) | Does positional encoding help? |
| [`graph_mlp/tau_e`](analysis/graph_mlp/tau_e/report.md) | Does the subject's `tau_e` as an input help? |
| [`isolation/graph_vs_local`](analysis/isolation/graph_vs_local/report.md) | Is correcting the graph filter better than correcting the local one? |
| [`isolation/local_form`](analysis/isolation/local_form/report.md) | Is a local correction better than a free local filter? |
| [`joint_filters/architecture`](analysis/joint_filters/architecture/report.md) | Do free joint MLPs beat a graph-only MLP? |
| [`joint_filters/corrections`](analysis/joint_filters/corrections/report.md) | Does correcting both filters beat correcting one? |

[Reference curves](analysis/reference_curves/report.md) score simple curves,
such as the mean spectrum of the other subjects, on the same scale.

Two older outputs are kept as they were generated, with the run names of that
time: the [November snapshot](analysis/loocv-vs-analytical/snapshots/) and
[`retrospective-statistics.json`](analysis/retrospective-statistics.json).

The table below is generated. Rebuild it and every report with
`python -m spectrome.learning.run <experiment> --report-only`.

<!-- runs:start -->
| Run | Filter | Layers | Epochs | LR | Mean r | Gain vs. analytical | Improved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`analytical_baselines/gamma/free_tau_gain_shape_lr1e-2`](analytical_baselines/gamma/free_tau_gain_shape_lr1e-2/summary.md) | Gamma (τ, gain, shape) |  | 5000 | 0.01 | 0.853429 | +0.001036 | 22/36 |
| [`analytical_baselines/gamma/free_tau_gain_shape_lr1e-3`](analytical_baselines/gamma/free_tau_gain_shape_lr1e-3/summary.md) | Gamma (τ, gain, shape) |  | 5000 | 0.001 | 0.853437 | +0.001044 | 22/36 |
| [`analytical_baselines/gamma/shared_tau_gain_lr1e-2`](analytical_baselines/gamma/shared_tau_gain_lr1e-2/summary.md) | Gamma (τ, gain) |  | 5000 | 0.01 | 0.853501 | +0.001108 | 24/36 |
| [`analytical_baselines/gamma/shared_tau_gain_lr1e-3`](analytical_baselines/gamma/shared_tau_gain_lr1e-3/summary.md) | Gamma (τ, gain) |  | 5000 | 0.001 | 0.853501 | +0.001108 | 24/36 |
| [`analytical_baselines/gamma/shared_tau_lr1e-2`](analytical_baselines/gamma/shared_tau_lr1e-2/summary.md) | Gamma (τ) |  | 5000 | 0.01 | 0.847303 | -0.005091 | 16/36 |
| [`analytical_baselines/gamma/shared_tau_lr1e-3`](analytical_baselines/gamma/shared_tau_lr1e-3/summary.md) | Gamma (τ) |  | 5000 | 0.001 | 0.840400 | -0.011993 | 17/36 |
| [`analytical_baselines/per_bin/lr1e-2`](analytical_baselines/per_bin/lr1e-2/summary.md) | Per-bin |  | 5000 | 0.01 | 0.865318 | +0.012924 | 32/36 |
| [`analytical_baselines/per_bin/lr1e-3`](analytical_baselines/per_bin/lr1e-3/summary.md) | Per-bin |  | 5000 | 0.001 | 0.862250 | +0.009856 | 31/36 |
| [`graph_mlp/nested_cv`](graph_mlp/nested_cv/summary.md) | MLP (selected) |  |  |  | 0.862390 | +0.009996 | 31/36 |
| [`graph_mlp/positional_encoding/large_K4`](graph_mlp/positional_encoding/large_K4/summary.md) | MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.863047 | +0.010654 | 32/36 |
| [`graph_mlp/positional_encoding/large_K8`](graph_mlp/positional_encoding/large_K8/summary.md) | MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.860938 | +0.008545 | 31/36 |
| [`graph_mlp/positional_encoding/medium_K4`](graph_mlp/positional_encoding/medium_K4/summary.md) | MLP | [128, 128, 128] | 5000 | 0.0003 | 0.862894 | +0.010501 | 34/36 |
| [`graph_mlp/positional_encoding/medium_K8`](graph_mlp/positional_encoding/medium_K8/summary.md) | MLP | [128, 128, 128] | 5000 | 0.0003 | 0.862796 | +0.010403 | 33/36 |
| [`graph_mlp/positional_encoding/small_K4`](graph_mlp/positional_encoding/small_K4/summary.md) | MLP | [32] | 5000 | 0.0003 | 0.862341 | +0.009947 | 31/36 |
| [`graph_mlp/positional_encoding/small_K8`](graph_mlp/positional_encoding/small_K8/summary.md) | MLP | [32] | 5000 | 0.0003 | 0.862304 | +0.009910 | 31/36 |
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
| [`isolation/graph/mlp_correction_medium_K4`](isolation/graph/mlp_correction_medium_K4/summary.md) | MLP correction | [128, 128, 128] | 5000 | 0.0003 | 0.863246 | +0.010853 | 33/36 |
| [`isolation/graph/mlp_correction_medium_K8`](isolation/graph/mlp_correction_medium_K8/summary.md) | MLP correction | [128, 128, 128] | 5000 | 0.0003 | 0.861621 | +0.009228 | 32/36 |
| [`isolation/graph/mlp_correction_medium_noPE`](isolation/graph/mlp_correction_medium_noPE/summary.md) | MLP correction | [128, 128, 128] | 5000 | 0.0003 | 0.861535 | +0.009141 | 29/36 |
| [`isolation/graph/per_bin_correction_lr1e-2`](isolation/graph/per_bin_correction_lr1e-2/summary.md) | Per-bin correction |  | 5000 | 0.01 | 0.863867 | +0.011473 | 34/36 |
| [`isolation/graph/per_bin_correction_lr1e-3`](isolation/graph/per_bin_correction_lr1e-3/summary.md) | Per-bin correction |  | 5000 | 0.001 | 0.860330 | +0.007937 | 28/36 |
| [`isolation/local/mlp_correction_medium_K4`](isolation/local/mlp_correction_medium_K4/summary.md) | MLP correction local | [128, 128, 128] | 5000 | 0.0003 | 0.853478 | +0.001084 | 23/36 |
| [`isolation/local/mlp_correction_medium_K8`](isolation/local/mlp_correction_medium_K8/summary.md) | MLP correction local | [128, 128, 128] | 5000 | 0.0003 | 0.855403 | +0.003009 | 26/36 |
| [`isolation/local/mlp_correction_medium_noPE`](isolation/local/mlp_correction_medium_noPE/summary.md) | MLP correction local | [128, 128, 128] | 5000 | 0.0003 | 0.852660 | +0.000267 | 24/36 |
| [`isolation/local/mlp_free_medium_K4`](isolation/local/mlp_free_medium_K4/summary.md) | MLP local | [128, 128, 128] | 5000 | 0.0003 | 0.849370 | -0.003023 | 19/36 |
| [`isolation/local/per_bin_correction_lr1e-2`](isolation/local/per_bin_correction_lr1e-2/summary.md) | Per-bin correction local |  | 5000 | 0.01 | 0.855143 | +0.002750 | 24/36 |
| [`isolation/local/per_bin_correction_lr1e-3`](isolation/local/per_bin_correction_lr1e-3/summary.md) | Per-bin correction local |  | 5000 | 0.001 | 0.855292 | +0.002899 | 24/36 |
| [`isolation/local/per_bin_free_lr1e-2`](isolation/local/per_bin_free_lr1e-2/summary.md) | Per-bin local |  | 5000 | 0.01 | 0.850788 | -0.001606 | 18/36 |
| [`isolation/local/per_bin_free_lr1e-3`](isolation/local/per_bin_free_lr1e-3/summary.md) | Per-bin local |  | 5000 | 0.001 | 0.851337 | -0.001056 | 21/36 |
| [`joint_filters/correction/medium_K4`](joint_filters/correction/medium_K4/summary.md) | MLP correction + MLP correction local | [128, 128, 128] | 5000 | 0.0003 | 0.861409 | +0.009015 | 30/36 |
| [`joint_filters/correction/medium_K8`](joint_filters/correction/medium_K8/summary.md) | MLP correction + MLP correction local | [128, 128, 128] | 5000 | 0.0003 | 0.859017 | +0.006624 | 30/36 |
| [`joint_filters/correction/medium_noPE`](joint_filters/correction/medium_noPE/summary.md) | MLP correction + MLP correction local | [128, 128, 128] | 5000 | 0.0003 | 0.860149 | +0.007755 | 29/36 |
| [`joint_filters/separate_mlps/large_K4`](joint_filters/separate_mlps/large_K4/summary.md) | MLP + MLP local | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.845024 | -0.007370 | 21/36 |
| [`joint_filters/separate_mlps/large_K8`](joint_filters/separate_mlps/large_K8/summary.md) | MLP + MLP local | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.852605 | +0.000212 | 23/36 |
| [`joint_filters/separate_mlps/large_noPE`](joint_filters/separate_mlps/large_noPE/summary.md) | MLP + MLP local | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.844232 | -0.008161 | 19/36 |
| [`joint_filters/separate_mlps/medium_K4`](joint_filters/separate_mlps/medium_K4/summary.md) | MLP + MLP local | [128, 128, 128] | 5000 | 0.0003 | 0.853145 | +0.000751 | 23/36 |
| [`joint_filters/separate_mlps/medium_K8`](joint_filters/separate_mlps/medium_K8/summary.md) | MLP + MLP local | [128, 128, 128] | 5000 | 0.0003 | 0.848586 | -0.003807 | 19/36 |
| [`joint_filters/separate_mlps/medium_noPE`](joint_filters/separate_mlps/medium_noPE/summary.md) | MLP + MLP local | [128, 128, 128] | 5000 | 0.0003 | 0.844176 | -0.008217 | 17/36 |
| [`joint_filters/separate_mlps/small_K4`](joint_filters/separate_mlps/small_K4/summary.md) | MLP + MLP local | [32] | 5000 | 0.0003 | 0.850424 | -0.001970 | 22/36 |
| [`joint_filters/separate_mlps/small_K8`](joint_filters/separate_mlps/small_K8/summary.md) | MLP + MLP local | [32] | 5000 | 0.0003 | 0.849057 | -0.003336 | 22/36 |
| [`joint_filters/separate_mlps/small_noPE`](joint_filters/separate_mlps/small_noPE/summary.md) | MLP + MLP local | [32] | 5000 | 0.0003 | 0.840451 | -0.011943 | 14/36 |
| [`joint_filters/shared_mlp/large_K4`](joint_filters/shared_mlp/large_K4/summary.md) | Shared graph/local MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.835983 | -0.016410 | 15/36 |
| [`joint_filters/shared_mlp/large_K8`](joint_filters/shared_mlp/large_K8/summary.md) | Shared graph/local MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.839601 | -0.012792 | 17/36 |
| [`joint_filters/shared_mlp/large_noPE`](joint_filters/shared_mlp/large_noPE/summary.md) | Shared graph/local MLP | [128, 128, 128, 128, 128] | 5000 | 0.0003 | 0.839138 | -0.013256 | 15/36 |
| [`joint_filters/shared_mlp/medium_K4`](joint_filters/shared_mlp/medium_K4/summary.md) | Shared graph/local MLP | [128, 128, 128] | 5000 | 0.0003 | 0.835296 | -0.017097 | 13/36 |
| [`joint_filters/shared_mlp/medium_K8`](joint_filters/shared_mlp/medium_K8/summary.md) | Shared graph/local MLP | [128, 128, 128] | 5000 | 0.0003 | 0.837224 | -0.015169 | 17/36 |
| [`joint_filters/shared_mlp/medium_noPE`](joint_filters/shared_mlp/medium_noPE/summary.md) | Shared graph/local MLP | [128, 128, 128] | 5000 | 0.0003 | 0.826241 | -0.026153 | 12/36 |
| [`joint_filters/shared_mlp/small_K4`](joint_filters/shared_mlp/small_K4/summary.md) | Shared graph/local MLP | [32] | 5000 | 0.0003 | 0.834062 | -0.018332 | 14/36 |
| [`joint_filters/shared_mlp/small_K8`](joint_filters/shared_mlp/small_K8/summary.md) | Shared graph/local MLP | [32] | 5000 | 0.0003 | 0.837839 | -0.014555 | 15/36 |
| [`joint_filters/shared_mlp/small_noPE`](joint_filters/shared_mlp/small_noPE/summary.md) | Shared graph/local MLP | [32] | 5000 | 0.0003 | 0.818873 | -0.033520 | 7/36 |
<!-- runs:end -->
