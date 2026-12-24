# Joint filters

Does learning the graph and local filters together improve held-out spectral
shape? The [catalog](../../configs/joint_filters.toml) declares three groups.
See the [run index](../runs.csv) for scores.

- `shared_mlp/` (9 runs): one MLP output fills both slots. There is no
  separate output or slot input, so both filters are the same curve. Mean
  held-out correlation is 0.819 to 0.840, below the analytical 0.8524.
- `separate_mlps/` (9 runs): two independent MLPs, trained together. Mean
  held-out correlation is 0.840 to 0.853. With positional encoding, mean
  training correlation is 0.859 to 0.865, so these runs lose score between
  training and held-out subjects.
- `correction/` (3 runs): two separate medium MLPs in the correction form
  described in [isolation](../isolation/README.md). Mean held-out correlation
  is 0.859 to 0.861 ([results](#joint-corrections)).

The first two groups use one learned curve for all subjects in both slots.
They drop the subject's fitted `tau_e` from the learned kernels, so their
scores do not separate that loss from optimization difficulty.
[Rankings and band error](../analysis/joint_filters/) cover all 21 runs.

## Joint corrections

Both filters are learned as `F_analytical * (1 + delta)` with separate medium
MLPs. The graph-only and local-only runs are the matched
[isolation](../isolation/README.md) runs. All use 36-fold LOOCV, 5000 epochs
and seed 7. Code: commit `4f137e3`. The runs were trained on a Linux ARM
machine and replay from their saved weights on the laptop. The isolation runs
were trained on the server.

**Gain** is mean held-out r minus the analytical 0.852393. **Jump folds** end
with a training loss more than 1% above the lowest loss of that fold.

| PE | Joint gain | Graph gain | Local gain | Joint − graph | Joint higher than graph | Joint − graph without jump folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | +0.0078 | +0.0091 | +0.0003 | −0.0014 | 19/36 | −0.0006 (32 subjects) |
| K = 4 | +0.0090 | +0.0109 | +0.0011 | −0.0018 | 18/36 | −0.0009 (25) |
| K = 8 | +0.0066 | +0.0092 | +0.0030 | −0.0026 | 20/36 | −0.0019 (16) |

| PE | Training gain: joint, graph, local | Jump folds: joint, graph, local | Median gain: joint, graph, local |
| --- | --- | --- | --- |
| none | +0.0110, +0.0105, +0.0063 | 4, 0, 4 | +0.0075, +0.0090, +0.0034 |
| K = 4 | +0.0138, +0.0129, +0.0068 | 8, 3, 8 | +0.0087, +0.0106, +0.0043 |
| K = 8 | +0.0142, +0.0127, +0.0081 | 16, 6, 5 | +0.0094, +0.0080, +0.0059 |

- **Learning both filters does not improve on learning the graph filter
  alone.** Mean held-out r is lower in all three pairs, although training gain
  is higher.
- **The size of that gap is uncertain.** About half the subjects score higher
  with the joint run, jump folds are more common in joint runs, and removing
  them shrinks the gap. At K = 8 the joint median is above the graph median.
- **Joint beats local-only** by +0.0036 to +0.0079 (27 or 28 of 36 subjects).
- **The single-filter gains do not add.** Their sums are +0.0094, +0.0119 and
  +0.0122.
- **Joint corrections beat the free-form separate MLPs** at the same size and
  PE (+0.008 to +0.016). The two forms differ in both subject `tau_e` and the
  starting point, so these runs do not say which one matters.
- **Gamma (30 Hz and above) is slightly worse than analytical** in all three
  joint runs.

These are differences in means and subject counts. No significance test was
run. [Band tables and figures](../analysis/joint_filters/corrections/) compare
the three joint runs with the six matched isolation runs.
