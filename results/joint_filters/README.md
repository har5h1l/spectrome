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
The [architecture report](../analysis/joint_filters/architecture/report.md)
compares them with the matched graph-only MLPs, and
[`ranking.csv`](../analysis/joint_filters/ranking.csv) ranks all 21 runs.

## Joint corrections

Both filters are learned as `F_analytical * (1 + delta)` with separate medium
MLPs. The graph-only and local-only runs are the matched
[isolation](../isolation/README.md) runs. All use 36-fold LOOCV, 5000 epochs
and seed 7. Code: commit `4f137e3`. The runs were trained on a Linux ARM
machine and replay from their saved weights on the laptop. The isolation runs
were trained on the server.

The [corrections report](../analysis/joint_filters/corrections/report.md)
compares the three joint runs with the six matched isolation runs. **Gain** is
mean held-out r minus the analytical 0.852393. **Jump folds** end with a
training loss more than 1% above the lowest loss of that fold.

- **Learning both filters does not improve on learning the graph filter
  alone.** Mean held-out r is lower in all three pairs (−0.0014 to −0.0026),
  although training gain is higher.
- **The size of that gap is uncertain.** About half the subjects score higher
  with the joint run, jump folds are more common in joint runs (4, 8 and 16 of
  36), and removing them shrinks the gap to −0.0006 to −0.0019. At K = 8 the joint
  median is above the graph median.
- **Joint beats local-only** by +0.0036 to +0.0079 (27 or 28 of 36 subjects).
- **The single-filter gains do not add.** Their sums are +0.0094, +0.0119 and
  +0.0122.
- **Joint corrections beat the free-form separate MLPs** at the same size and
  PE (+0.008 to +0.016). The two forms differ in both subject `tau_e` and the
  starting point, so these runs do not say which one matters.
- **Gamma (30 Hz and above) is slightly worse than analytical** in all three
  joint runs.

These are differences in means and subject counts. No significance test was
run.
