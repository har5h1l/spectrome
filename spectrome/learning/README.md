# Learned SGM filters

A learned filter maps angular frequency to one complex value per frequency.
The model has two places, or **slots**, for it. The `graph` slot replaces the
excitatory kernel in graph propagation. The `local` slot replaces it in the
local response. A slot that is not learned keeps the subject's analytical
kernel. The seven fitted SGM parameters never change during training, so the
scores describe spectral shape conditional on parameters fitted to the same MEG.

## Run an experiment

```bash
python -m spectrome.learning.run isolation                  # train what is missing, then report
python -m spectrome.learning.run isolation --only local/    # only runs whose ID starts with local/
python -m spectrome.learning.run isolation --report-only    # rebuild tables and figures; never train
python -m spectrome.learning.run isolation --dry-run        # check the config and print its runs
```

One command does everything for one file in `configs/`:

1. Expand the config into full run settings and check them.
2. Check every existing run folder. An unfinished folder or one with other
   settings stops the command before anything trains.
3. Train the missing runs, one after another.
4. Replay every run from its saved weights and rebuild its tables and figures.
5. Rebuild the experiment's ranking, its comparisons and the run index.

## Where things are

| File | Job |
| --- | --- |
| `run.py` | The command above |
| `experiments.py` | Read `configs/<experiment>.toml` into checked runs and comparisons |
| `data.py` | Prepare the cohort and build, load and check the cache |
| `spectra.py` | Predict spectra and score them |
| `training.py` | Fit one model; leave-one-subject-out cross-validation (LOOCV) |
| `nested_cv.py` | Nested cross-validation |
| `records.py` | Save a run, load it and verify that it replays |
| `analysis/metrics.py` | Every calculation behind the reports |
| `analysis/figures.py` | Every figure |
| `analysis/report.py` | Write the tables, figures and summaries |
| [`../filters/`](../filters/) | The filters themselves; `filter_set.py` builds them from a config |

## Write a config

A run gives only what differs from `[defaults]`:

```toml
[[runs]]
id = "sweep/h32_sigmoid_e500_lr1e-3"   # saved in results/<experiment>/<id>/
hidden_sizes = [32]
activation = "sigmoid"
epochs = 500
learning_rate = 0.001
```

- `graph`: `mlp` (default), `gamma`, `per_bin` or `analytical`.
- `local`: `analytical` (default), `mlp`, `gamma`, `per_bin`, or `shared`,
  where the graph MLP's output fills both slots. Two learned slots use the same
  settings but separate weights.
- `form`: `free` (default) learns the kernel. `correction` learns `delta` in
  `F_analytical * (1 + delta)`, for `mlp` and `per_bin`. `delta` is the same for
  every subject and starts at zero, so training starts at the analytical model.
- MLP: `size` (a name from `[sizes]`) or `hidden_sizes`, `activation` (default
  `tanh`), `harmonics` and `tau_e = true`, which adds the subject's
  `tau_e / 0.01` as an input.
- `harmonics = K` adds `sin(k π x)` and `cos(k π x)` for k = 1 to K, with
  `x = f / 45` and K from 0 to 8.
- Gamma: `learn` and `init`. Free per-bin: `init`.
- `epochs`, `learning_rate` and `seed`.
- A nested run lists earlier run IDs as `candidates` and gives its fold and
  seed settings.

The loader rejects a setting that the run would not use.

A comparison names one saved run per label in each row, from any experiment.
The first label is compared with each of the others:

```toml
[[comparisons]]
id = "graph_vs_local"                  # saved in results/analysis/<experiment>/<id>/
question = "Does correcting the graph filter generalize better than correcting the local filter?"
labels = ["Graph", "Local"]
rows = [
  { name = "MLP, K = 4", runs = ["isolation/graph/mlp_correction_medium_K4", "isolation/local/mlp_correction_medium_K4"] },
]
```

`[reference_curves]` names the one run that the
[reference curves](../../results/analysis/reference_curves/report.md) use.

## How runs are evaluated

**LOOCV** trains fresh filters on 35 subjects with Adam for a fixed number of
epochs, predicts the remaining subject once, and repeats for all 36. The loss
is 1 − mean r over all training subjects in one batch. The final epoch is
always used, so no held-out score chooses anything.

**Nested CV** adds an inner loop. For each outer fold, every candidate is
cross-validated on the outer training subjects only. The candidate with the
best pooled subject mean is refitted on all of them and predicts the outer
subjects once.

**r** is the Pearson correlation over frequency between predicted and measured
spectra after magnitude, five-bin smoothing, square root and demeaning,
averaged over regions. The reports split 1 − r exactly over frequencies.

## What a run saves

| File | Content |
| --- | --- |
| `config.json` | Settings, cache and weights hashes, code version and runtime |
| `results.pt` | Held-out predictions, filters, scores and loss histories |
| `weights.pt` | Fitted weights of every fold (local only) |
| `training.log` | Progress (local only) |
| `tables/`, `figures/summary/`, `summary.md` | Report, rebuilt from the files above |

A run is complete only after its weights reproduce every saved prediction,
filter and held-out score at 1e-12. Every report repeats that check first.

Loss histories and filter values are only in `results.pt`. This reads the loss
of a LOOCV run's first fold at every epoch:

```python
import torch

results = torch.load("results/<experiment>/<id>/results.pt", weights_only=True)
loss = [step["train_loss_before_step"] for step in results["folds"][0]["history"]]
```

All runs use one cache, `results/caches/cohort.pt`, named by its SHA-256 in the
config. It holds each subject's graph eigenmodes and is too large for Git.
`spectrome.learning.data.build_cache(path)` builds it. A rebuilt file has
another hash because it records its source paths. Changing the forward model
invalidates the cache.

## Checks

```bash
pytest                   # everything; needs the local cache and weights
pytest -m "not slow"     # what GitHub runs
ruff check .
```
