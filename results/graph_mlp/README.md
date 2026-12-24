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
- The six positional-encoding runs use K = 4 and K = 8 at each of three sizes.
  The sweep supplies their matched frequency-only references (K = 0).

Reports: [size](../analysis/graph_mlp/size/report.md),
[positional encoding](../analysis/graph_mlp/positional_encoding/report.md) and
[τe input](../analysis/graph_mlp/tau_e/report.md). The
[catalog](../../configs/graph_mlp.toml) declares every run.
