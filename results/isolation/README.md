# Isolation

What does each learned filter contribute when the other filter stays
analytical? The [catalog](../../configs/isolation.toml) declares 13 runs, all
36-fold LOOCV with 5000 epochs and seed 7. No run has been launched yet.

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
