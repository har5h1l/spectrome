# Graph MLP

Can a learned graph filter improve held-out spectral shape? The local kernel
is analytical in the sweep, τe-conditioned runs and nested evaluation. See the
[run index](../runs.csv) for settings and results.

- The 20 frequency-only sweep runs vary width, depth, activation, epoch
  budget and learning rate. The medium reference reached mean held-out
  correlation 0.8626.
- The eight τe-input runs condition on a frozen, MEG-fitted subject parameter.
  The best saved score was 0.867290.
- The [nested evaluation](nested_cv/summary.md) uses five outer folds and
  five inner folds with six candidate settings. Its mean outer score was 0.8624.

The [PE catalog](../../configs/graph_mlp.toml) declares K8 and K4 for each of
the three sizes. The sweeps supply their matched frequency-only references.
