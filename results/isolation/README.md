# Isolation

What does each learned filter contribute when the other filter stays
analytical? The [catalog](../../configs/isolation.toml) declares 13 runs, all
36-fold LOOCV with 5000 epochs and seed 7. All 13 runs are complete and replay
from their saved weights. Code: commit `7e7c68d`.

A **correction** learns `delta` in `F_analytical * (1 + delta)`. It starts at
zero, so training starts at the analytical model, and it keeps each subject's
fitted `tau_e`. A **free** filter learns the kernel itself, the same for every
subject. `delta` is also the same for every subject.

| Group | Runs | Purpose |
| --- | --- | --- |
| `local/` | MLP correction, 3 × 128, no PE, K = 4, K = 8 | Can a learned local filter improve on the analytical one? |
| `local/` | Per-bin correction, learning rates 0.001 and 0.01 | The same question without MLP smoothness |
| `local/` | Per-bin free, both rates | With the per-bin correction, tests subject `tau_e` and the starting point together |
| `local/` | MLP free, 3 × 128, K = 4 | The local filter of the earlier joint runs, trained alone |
| `graph/` | The same five corrections | Matched comparison with `local/` |

The free runs differ from the corrections in two ways: they drop subject
`tau_e` and they start away from the baseline. The earlier graph-only runs in
[`graph_mlp`](../graph_mlp/README.md) are free filters, so `graph/` is the
matched reference for `local/`.

## Results

The analytical model has mean held-out correlation r = 0.852393. **Gain** is a
run's mean r minus that value. **Training gain** is the same difference on the
35 training subjects, averaged over folds. **Jump folds** end with a training
loss more than 1% above the lowest loss of that fold (see below).

| Matched correction | Local gain | Graph gain | Graph − local | Graph higher | Jump folds (local, graph) | Graph − local without jump folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP, no PE | +0.0003 | +0.0091 | +0.0089 | 30/36 | 4, 0 | +0.0071 (32 subjects) |
| MLP, K = 4 | +0.0011 | +0.0109 | +0.0098 | 30/36 | 8, 3 | +0.0084 (25) |
| MLP, K = 8 | +0.0030 | +0.0092 | +0.0062 | 29/36 | 5, 6 | +0.0072 (26) |
| Per-bin, LR 0.001 | +0.0029 | +0.0079 | +0.0050 | 29/36 | 0, 0 | +0.0050 (36) |
| Per-bin, LR 0.01 | +0.0028 | +0.0115 | +0.0087 | 30/36 | 0, 0 | +0.0087 (36) |

| Free local filter | Gain | Training gain | Improved | Jump folds |
| --- | ---: | ---: | ---: | ---: |
| Per-bin, LR 0.001 | −0.0011 | +0.0079 | 21/36 | 0 |
| Per-bin, LR 0.01 | −0.0016 | +0.0084 | 18/36 | 5 |
| MLP, K = 4 | −0.0030 | +0.0036 | 19/36 | 9 |

Training gains of the corrections are +0.006 to +0.010 (local) and +0.010 to
+0.019 (graph).

- **Graph correction generalizes better than local correction.** This holds in
  all five matched pairs, including the two per-bin pairs, which have no jumps.
- **Local corrections gain little on held-out subjects** (+0.0003 to +0.0030),
  although they gain +0.006 to +0.010 in training.
- **The free local filters score below the analytical model**, and about 0.004
  below the local per-bin correction at the same rate. The two forms differ in
  both subject `tau_e` and the starting point, so these runs do not say which
  one matters.
- **The graph MLP corrections tie the earlier free graph MLPs.** Mean r is
  0.8615 to 0.8632 here and 0.8626 to 0.8629 for the medium runs in
  [`graph_mlp`](../graph_mlp/README.md) (no PE, K = 4, K = 8). The medium
  τe-input run reached 0.8662.

These are differences in means and subject counts. No significance test was run.

## Late loss jumps

The loss is 1 − mean training r. The check uses every epoch of each fold and
compares the final weights with the lowest recorded loss of that fold. 40 of
468 folds end more than 1% above it. The worst is 12% (`local/mlp_free_medium_K4`,
fold 26). All 40 are in MLP runs or in the free per-bin run at rate 0.01. No
per-bin correction fold has one.

- **Ranking of graph over local:** unchanged. Removing every subject with a jump
  in either run of a pair leaves a difference of +0.007 to +0.008 for the MLPs.
- **Small local gains:** sensitive. Without its own jump folds, the local K = 4
  correction gains +0.0032 instead of +0.0011, and no PE gains +0.0017 instead
  of +0.0003. Do not rank the local MLP corrections against each other or
  against the per-bin corrections.
- **Size in training:** ending at the best epoch would raise mean training r by
  about 0.0018 at most in any run. The held-out effect is unknown, because only the
  final-epoch weights are saved.

## Frequency bands

[Band tables and figures](../analysis/isolation/band_error/) split 1 − r by
frequency.

- Graph corrections reduce misfit mostly in beta and alpha.
- In gamma (30 Hz and above), the graph MLP corrections are slightly worse than
  analytical (5 to 10 of 36 subjects improve). The graph per-bin corrections
  are better (30 and 31 of 36).
- Local corrections change mean gamma misfit by −0.0001 (better) to +0.0005
  (worse).
