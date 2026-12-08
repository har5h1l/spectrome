# Learned SGM filters

A learned filter maps angular frequency to a complex kernel. The graph slot
replaces the excitatory kernel in graph propagation. The local slot replaces
it in `Hed` and `Heid`. An analytical slot uses the subject's fixed shape-2
gamma kernel. All seven fitted SGM parameters and the graph preparation stay
fixed. The historical runs learned the graph slot. Their scores describe
spectral shape conditional on MEG-fitted parameters.

## Configure and inspect an experiment

`configs/<experiment>.toml` declares an ordered list of runs. Each run ID
maps to `results/<experiment>/<id>/`. A run gives only what differs from
`[defaults]`; the loader expands it to the saved `model_config` and
`training_config`. The short keys are:

- `graph`: `mlp` (default), `gamma` or `per_bin`.
- `local`: `analytical` (default), `shared` (the graph MLP also fills the
  local slot) or `mlp` (a separate local MLP with the same settings).
- MLP settings: `size` (a name from `[sizes]`) or `hidden_sizes`,
  `activation` (default `tanh`), `harmonics` (default 0) and `tau_e = true`.
- Gamma and per-bin settings: `learn` and `init`.
- `epochs`, `learning_rate` and `seed`.
- A nested-CV run gives its protocol settings and lists earlier run IDs in
  the same file as `candidates`.

```toml
[[runs]]
id = "sweep/h32_sigmoid_e500_lr1e-3"
hidden_sizes = [32]
activation = "sigmoid"
epochs = 500
learning_rate = 0.001
```

The catalog does not record which runs are done. A run is complete when its
results folder holds a complete `config.json`, and the test suite checks
that every saved record equals its catalog expansion.

The historical `tau_e` group adds the subject's fixed `tau_e / 0.01` as
an input. Filter modules declare their subject inputs with `context_keys`
and use the same `forward(omega, context)` interface.

```bash
python -m spectrome.learning.run graph_mlp --dry-run
python -m spectrome.learning.run graph_mlp --only tau_e/ --dry-run
```

The default action runs the selected entries in declaration order. The
loader validates existing folders first and skips a complete run only when
its settings and replay agree. A missing historical record, cache mismatch,
or incomplete or conflicting folder stops the queue. Fits use the pinned
`results/caches/cohort.pt`. Prepare the cache separately with
`spectrome.learning.data.generate_training_data`. A forward source change
requires a verified cache rebuild and a reviewed cache hash update.

## Positional encoding and joint filters

The MLP receives the raw normalized frequency `x = f / 45` followed by
`sin(k π x)` and `cos(k π x)` for each successive harmonic from 1 through
`K`. Set `harmonics` to an integer from 0 through 8. At `K = 0`, the
network and its seeded initialization match the frequency-only reference.

With `local = "shared"`, one MLP produces the response used in both slots.
The weights file stores it once. With `local = "mlp"`, the two MLPs have
independent weights and one optimizer updates both through the spectral loss.
The graph and local responses are both saved on the fitted and dense grids.

```bash
python -m spectrome.learning.run joint_filters --dry-run
python -m spectrome.learning.run graph_mlp --only positional_encoding/ --dry-run
```

The joint catalog lists 18 runs with medium first, then small and large.
Each size starts with both noPE and K8 configurations before K4. The six
graph-only PE runs follow the joint experiment. The medium K8 shared and
separate fold-0 smoke fits are the next checkpoint and require separate
authorization.

## Artifacts and verification

Each run writes `config.json`, `results.pt`, `weights.pt`, `tables/`,
`summary.md` and the four cohort summary figures. The config records the
cache and weights SHA-256, settings, runtime metadata and training provenance.
Migrated runs preserve their original launch and source identity under
`original`. Cache and weight files are local and Git-ignored.

Each `weights.pt` holds one record per fold with its subject IDs, model
settings and state dict. The file is replaced atomically as folds complete.
`results.pt` holds saved predictions, filter values, scores and histories.
MLP responses are also exported on a 0.1 Hz grid from 2 through 45 Hz.
Per-bin values stay on the fitted 40-bin grid. Progress logs record fold
start and end plus the first, last and every 100th epoch. Full recorded
per-epoch curves live in `tables/training_history.csv`.

LOOCV fits fixed epochs with fresh weights and Adam in each fold. Nested CV
uses the same storage contract, with candidate configurations, inner
memberships and scores, selected refits and held-out outer predictions.
The historical nested run retains full outer-refit histories and the
periodic inner losses that were printed during the original launch.
Replay verifies predictions and filters at absolute and relative tolerances
of 1e-12.

## Analyze saved results

```python
from spectrome.learning.analysis import analyze_run

analyze_run("results/graph_mlp/sweep/h32_tanh_e500_lr1e-3")
```

Pass `per_subject=True` for subject figures. Use the run index to choose
completed runs by experiment, filter, size, harmonics or other settings.

```bash
python -m spectrome.learning.analysis.index
python -m spectrome.learning.analysis.rankings ranking --experiment graph_mlp
python -m spectrome.learning.analysis.band_error --experiment analytical_baselines
python -m spectrome.learning.analysis.filter_shape
```

The ranking command accepts `--run-ids`. Use explicit run IDs for a named
comparison snapshot to keep its family fixed. Band analysis accepts
optional run IDs and splits the held-out spectral misfit into delta, theta,
alpha, beta and gamma bands. The filter-shape command overlays the saved
frequency-only MLPs, per-bin fits and analytical controls and measures
per-bin harmonic content on the fitted grid.

## Checks

```bash
pytest
pytest -m "not slow"
ruff check .
```

The full suite uses local cohort artifacts where available. The fast suite
runs without the ignored experiment cache and weights.
