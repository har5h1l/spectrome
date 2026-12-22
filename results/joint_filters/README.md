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
- `correction/` (3 runs, not launched): two separate medium MLPs in the
  correction form described in [isolation](../isolation/README.md).

The first two groups use one learned curve for all subjects in both slots.
They drop the subject's fitted `tau_e` from the learned kernels, so their
scores do not separate that loss from optimization difficulty.
[Rankings and band error](../analysis/joint_filters/) cover these 18 runs.
