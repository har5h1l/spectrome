# Learned filters: training and analysis

This package trains the filters in `spectrome/filters/` (MLP, gamma and
per-bin) inside the spectral graph model (SGM), evaluates them by
leave-one-subject-out cross-validation (LOOCV) or nested cross-validation,
and writes reports from the saved results.

A learned filter replaces one excitatory kernel of the SGM with one complex
value per frequency. The SGM equations live in `spectrome/forward/`, where
`evaluate_response_torch` takes optional `Fe_graph` and `Fe_local` kernels.
`Fe_graph` replaces the excitatory kernel in the graph term; `Fe_local`
replaces it in `Hed` and `Heid`. `None` keeps the analytical kernel, and each
target falls back on its own. The analytical kernel is the shape-2 case of
`gamma_kernel` in `spectrome/filters/gamma.py`. The seven fitted SGM
parameters stay fixed. Saved runs learn only `Fe_graph`.

By default the MLP maps normalized angular frequency to one shared complex
graph filter. With `tau_e_conditioned: true` it also receives each subject's
fixed `tau_e`, scaled by 0.01 s, at every frequency. All subjects in a fold
share the learned weights.

The `spectrome/filters/` package imports nothing else from the repository.
Editing the forward model or `spectrome/filters/gamma.py` changes the
forward hash stored in new caches, so those caches must be rebuilt.

## Code layout

```text
learning/
  paths.py                     repository, results/ and configs/ locations; cache path rule
  spectra.py                   spectral prediction, correlation, and scoring
  data/
    data.py                    cohort loading and forward-input preparation
    helpers.py                 input and cache checks
  training/
    training.py                train_filter(): fit one FilterSet
    loocv.py                   run_loocv(): leave-one-out loop
    nested_cv.py               nested selection, outer refitting, and nested records
    run.py                     one experiment or a declared batch
    settings.py                default settings and validation
    queue.py                   command line, run queues, and the completed-run check
    splits.py                  outer and inner subject splits
    records.py                 run folders, config.json, logs, checkpoints, JSON files
  analysis/
    analysis.py                analyze_run(): tables, figures, and summary.md
    loading.py                 load a saved LOOCV run and replay its checkpoints
    nested.py                  verify a saved nested run
    reports.py                 table rows, summary text, and plot inputs
    plots.py                   spectra, filters, training curves, and scores
    statistics.py              paired Fisher-z test and Bonferroni correction
    loocv_statistics.py        saved-run ranking and baseline snapshots
    band_error.py              split held-out misfit (1 - r) by frequency and band
    index.py                   results/runs.csv and the run table in results/README.md

filters/                       spectrome/filters/, the filters themselves
  common.py                    filter contract, FilterSet, build_filters, config forms, display_name
  gamma.py                     gamma_kernel and GammaFilter (learn tau, gain, shape)
  per_bin.py                   PerBinFilter: one free complex value per frequency bin
  mlp.py                       FeGraphMLP
```

Run settings live in the top-level `configs/` folder:
`configs/mlp_runs.json` (the fixed MLP runs), `configs/filter_ladder_runs.json`
(the gamma and per-bin runs) and `configs/nested_protocol.json`.

## Config forms

`build_filters(config, omega)` makes a `FilterSet` from either config form.
The legacy flat form (`hidden_sizes`, `omega_scale`, `activation`,
`tau_e_conditioned`) means `graph: mlp, local: analytical`. The `filters`
form is `{"filters": {"graph": {"type": ...}, "local": {"type": ...}}}` with
types `analytical`, `gamma`, `per_bin` and `mlp`. A `FilterSet` saves
checkpoints in the layout of its form: legacy configs keep `network.*` keys,
`filters` configs use `filters.<target>.<name>`, and
`load_checkpoint_state_dict` reads both. `display_name(config)` gives the
label used in reports and plots, for example `MLP`, `Gamma (τ)` or `Per-bin`.

A fixed LOOCV run takes either form. Pass `run_experiment(...,
filters={"graph": ..., "local": ...})`, or write a queue entry whose
`parameters` are exactly `filters`, `epochs`, `learning_rate` and `seed`.
Nested cross-validation takes flat MLP candidates only.

## Data preparation and fitting

`data/data.py` holds the preparation phase:

1. `prepare_cohort()` loads aligned connectivity, fitted parameters, and measured MEG.
2. `generate_training_data()` prepares fixed graph and eigenmode inputs and
   saves them with the raw targets in a cache. It makes no synthetic MEG.
3. `prepare_spectral_subject()` prepares the fixed local responses and
   transforms the targets once before fitting.

`training/training.py` holds `train_filter()`. It receives its training
subjects, builds a fresh `FilterSet` and Adam optimizer, and returns the
fitted filters and the loss history. It does not choose held-out subjects,
rank configurations, write run folders, or make reports.

The training arithmetic: CPU float64, the declared seed reset just before the
filters are built, one full-batch Adam update per epoch, and loss equal to one
minus the mean subject spectral correlation. Each subject score averages its
regional correlations. The spectral transformation is magnitude, zero-padded
`[1,2,5,2,1]/11` smoothing, square root with a `1e-12` floor, and frequency
demeaning. Histories record the loss before each optimizer update.
`spectrome/tests/test_seeded_trace.py` pins one seeded fit bit for bit.

## Running experiments

```python
from spectrome.learning.training.run import run_experiment

run_dir = run_experiment(
    "results/mlp/local/my_run",
    hidden_sizes=(32,), activation="tanh",
    epochs=500, learning_rate=0.001, seed=7,
)
```

Without a nested protocol this runs one fixed configuration through the LOOCV
loop in `training/loocv.py`. Each fold trains on the other subjects and
evaluates the held-out subject after the last epoch. Without a run folder the
run goes to `results/<family>/loocv_<timestamp>_seed<seed>`, where the family
is `mlp`, `gamma`, `per_bin` or `<type>/local`. An existing folder is refused.

`run_experiments()` runs a batch. With no arguments it reads
`configs/mlp_runs.json`:

```bash
python -m spectrome.learning.training.run
python -m spectrome.learning.training.run --queue configs/filter_ladder_runs.json
```

Each entry's `results_dir` is relative to `results/`. A batch skips complete
runs whose saved settings match and starts the missing ones. A skip first
re-verifies the saved run against the current code, so a batch stops at the
first run whose cache has an older forward hash. Put new runs in their own
file. Importing the package starts nothing.

### Caches

A run either prepares its own cache (saved in the run as `cache/cohort.pt`)
or uses a shared cache passed as `cache_source`. A shared cache is not copied:
the run records its path in `config.json` (`cache_path`, relative to the
repository when inside it) together with its sha256 (`cache_sha256`). Every
load checks that hash. The shared caches are in `results/caches/`; see
`results/README.md` for which runs used which cache. A queue entry may set
`cache_source` (relative to the repository) so several runs share one cache.

### Nested cross-validation

```bash
python -m spectrome.learning.training.run \
  --protocol configs/nested_protocol.json \
  --cache-source results/caches/cohort_v1.pt \
  --run-dir results/mlp/<new_folder>
```

The protocol compares six MLP settings from `configs/mlp_runs.json` (named by
their `results_dir`), with split seed 1701 and training seed 7, in five outer
and five inner folds: 150 inner fits and five outer refits. The declared
contrast is the selected MLP against the analytical filter. All three
arguments are required together; an incomplete command fails before training.

The same `run_experiment()` takes a protocol dictionary
(`outer_strategy`, `outer_folds`, `inner_folds`, `split_seed`,
`training_seed`, `candidate_run_ids`, `declared_comparisons`) and a
`cache_source`. Model settings belong in the protocol's candidates.
`candidate_run_ids` select entries by `results_dir` from
`configs/mlp_runs.json`, or from `training_runs_path` when given; inside a
`run_experiments(config_path)` batch they refer to that same file. Each fit
starts from fresh weights. Candidate seeds must match `training_seed`.
Unknown or duplicate IDs fail before a run folder is created. The run's
`config.json` saves the expanded candidate settings, and analysis uses that
copy.

`training/nested_cv.py` selects settings on inner validation subjects drawn
only from each outer training set, refits a fresh model on the whole outer
training set, and evaluates the outer test subjects. Every fit calls
`train_filter()`. Selection uses the pooled mean raw subject correlation,
with equal subject weight; the first declared candidate wins an exact tie.
Its main loop is commented in six steps: prepare splits, compare candidates on
inner folds, select, refit, evaluate the outer test subjects, and save.

All candidate settings and all outer splits are checked before the first
fit. Cache checks require agreement between frequencies in Hz, angular
frequencies and each subject's cached graphs, and check subject IDs,
parameter snapshots, region indices, graph sizes and finite inputs. They do
not independently establish the recorded subject alignment. Both run types
record the Git revision, working-tree status, Torch version, thread count,
device and precision.

Earlier configuration choices used this cohort, so nested evaluation cannot
make it untouched. The fixed SGM parameters were fitted to MEG, so this is not
a structure-only prediction.

## Analysis

```python
from spectrome.learning.analysis import analyze_run

outputs = analyze_run("results/mlp/sweep/h32_tanh_e500_lr1e-3")
```

`analyze_run()` handles LOOCV and nested folders. It loads the saved run,
replays every checkpoint without fitting, checks that files, subjects,
settings, seeds, predictions and summaries agree, and only then rewrites the
run's `tables/`, `figures/` and `summary.md`. An invalid run fails before any
report is written. Nothing repairs saved results or resumes an incomplete run.
The queue's completed-run check uses the same loader.

Normalized spectra and correlation describe shape, not calibrated absolute
power. Sample-SD bands show variation across subjects, not confidence
intervals. Nested reports draw one loss curve per outer refit and plot outer
subjects in the source cohort order; inner validation scores are not plotted.

`python -m spectrome.learning.analysis.index` rewrites `results/runs.csv` and
the run table in `results/README.md` from the saved `config.json` files and
score tables.

### Statistics

`statistics.py` has the paired test: each subject's mean regional r,
transformed with Fisher's `atanh`, enters a two-sided paired t-test, matched
by subject ID. `compare_saved_run_to_analytical(run_dir, contrast=...)` and
`compare_saved_runs(run_a, run_b, contrast=...)` apply it to saved runs.
These retrospective tests are exploratory: configuration choices used this
cohort, and LOOCV training sets overlap.

`loocv_statistics.py` makes a descriptive ranking or a dated snapshot:

```bash
python -m spectrome.learning.analysis.loocv_statistics ranking
python -m spectrome.learning.analysis.loocv_statistics snapshot --snapshot-id <date>-<label>
```

Both default to the 16 historical MLP runs (old IDs 0–15). Use
`--run-ids RUN [RUN ...]` with paths relative to `results/` for another set,
and `--reference-run RUN` if the list omits the default reference
(`mlp/sweep/h8_sigmoid_e100_lr1e-3`), which supplies the analytical scores.
MLP and `filters` runs can be mixed. A run whose cache has an older forward
hash must match the reference cache in every other field and pass the same
checkpoint replay.

Outputs go to `results/analysis/loocv-vs-analytical/`. `ranking.csv` holds
subject-level means, sample SDs, paired gains and improvement counts. Each
snapshot folder holds `comparisons.csv` and `family.json`: one paired
Fisher-z test per listed run against the analytical filter, Bonferroni
corrected across those tests, with unadjusted 95% Fisher-z intervals. Use a
new snapshot ID whenever the run list or saved results change. The snapshot
`2026-11-15-runs-0-19` and the tracked `ranking.csv` predate the results
reorganization and name runs by their old IDs. `presentations/results_packet/`
formats one finished snapshot as slides.

### Band error

`band_error.py` splits each saved run's held-out misfit by frequency. After the
loss transform and unit-norm scaling, `1 - r = sum_f (x_f - y_f)^2 / 2` exactly,
so each frequency's term is its share of the misfit. Terms are averaged over
regions and subjects and summed within bands (delta 2–4, theta 4–8, alpha 8–13,
beta 13–30, gamma 30–45 Hz; edges go to the higher band). It reads only saved
predictions and the run's cache (sha256 checked), and fails if a subject's terms
do not add up to the saved `1 - r` to within 1e-10.

```bash
python -m spectrome.learning.analysis.band_error            # default run set
python -m spectrome.learning.analysis.band_error per_bin/lr1e-2 mlp/sweep/<name>
```

Outputs go to `results/analysis/band_error/`: `bands.csv`, `per_frequency.csv`,
and `per_frequency.png`. The `summary.md` there is written by hand.

## Checks

Install once with `pip install -e ".[dev]"`, then:

```bash
pytest -m "not slow"     # fast suite, as in CI
pytest                   # full suite, including the real-cohort and saved-run tests
ruff check .
```

Tests cover seeded training, graph and spectrum parity, subject isolation,
nested selection, checkpoint loading, queue handling, statistics and cache
validation. Tests marked `slow` read the full cohort or saved local results.
