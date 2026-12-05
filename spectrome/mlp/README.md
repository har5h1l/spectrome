# Shared graph-filter training

This package trains the filters in `spectrome/filters/`: the MLP, gamma and
per-bin filters. By default the MLP maps normalized angular frequency to one shared complex
graph filter. Fixed LOOCV runs can set `tau_e_conditioned: true` to also
supply each subject's fixed `tau_e`, scaled by 0.01 seconds, at every
frequency. All subjects in a fold use the same learned weights. The
resulting graph filter depends on the subject's supplied `tau_e`.
The analytical local filter and seven fitted SGM parameters remain fixed.
The SGM equations live in `spectrome/forward/`. There, `evaluate_response_torch`
takes optional `Fe_graph` and `Fe_local` kernels, one complex scalar per
frequency. `Fe_graph` replaces the excitatory kernel in the graph term and
`Fe_local` replaces it in `Hed` and `Heid`; None keeps the analytical kernel.
Each target falls back to the analytical kernel on its own. The analytical
kernel is the shape-2 case of `gamma_kernel`, which lives in
`spectrome/filters/gamma.py`. Saved runs use only `Fe_graph`. Editing the
forward file or `spectrome/filters/gamma.py` changes the hash stored in new
caches, so those caches must be rebuilt.

The filters themselves live in the top-level `spectrome/filters/` package,
which imports nothing else from the repository. This package trains them.

## Code layout

```text
mlp/
  model.py                     re-exports FeGraphMLP from spectrome/filters/mlp.py
  spectra.py                   spectral prediction, correlation, and scoring
  data/
    data.py                    cohort loading and forward-input preparation
    helpers.py                 input and cache checks
  training/
    training.py                train_filter(): fit one FilterSet
    loocv.py                   run_loocv(): leave-one-out loop
    nested_cv.py               nested selection and outer refitting
    run.py                     one experiment or a declared batch
    helpers.py                 settings, splits, run records, checkpoints, and logs
    training_runs.json         existing fixed-configuration training settings
  analysis/
    analysis.py                score tables and reports
    plots.py                   spectra, filters, and training curves
    statistics.py              paired tests and Bonferroni correction
    loocv_statistics.py        saved-run ranking and baseline snapshots
    helpers.py                 loading, verification, and shared utilities
```

```text
filters/                       spectrome/filters/, not under mlp/
  common.py                    filter contract, FilterSet, build_filters, config forms
  gamma.py                     gamma_kernel and GammaFilter (learn tau, gain, shape)
  per_bin.py                   PerBinFilter: one free complex value per frequency bin
  mlp.py                       FeGraphMLP
```

`build_filters(config, omega)` makes a `FilterSet` from either config form.
The legacy flat form (`hidden_sizes`, `omega_scale`, `activation`,
`tau_e_conditioned`) is read as `graph: mlp, local: analytical`. The new form is
`{"filters": {"graph": {"type": ...}, "local": {"type": ...}}}` with types
`analytical`, `gamma`, `per_bin` and `mlp`. A `FilterSet` saves checkpoints in
the layout of its config form: legacy configs keep the `network.*` keys, new
configs use `filters.<target>.<name>`, and `load_checkpoint_state_dict` reads
both.

A fixed LOOCV run takes either form. `run_experiment(..., filters={"graph": ...,
"local": ...})` and a queue entry whose `parameters` are exactly `filters`,
`epochs`, `learning_rate` and `seed` run a `filters` config; leave the flat MLP
settings at their defaults. The run record stores `model_config:
{"filters": ...}`, and the queue skips a completed run only if that config
matches. A queue entry may add `cache_source` so several runs share one
verified cache. `python -m spectrome.mlp.training.run --queue FILE` runs a
batch from another JSON file; use a separate file for new runs, because the
default queue re-verifies every saved run against the current forward hash
and stops at the first one with an older cache. Nested cross-validation takes
flat MLP candidates only.

## Data preparation and fitting

`data/data.py` contains the preparation phase:

1. `prepare_cohort()` loads aligned connectivity, fitted parameters, and measured MEG.
2. `generate_training_data()` prepares fixed graph/eigenmode inputs and saves
   them with raw targets in a cache. It does not generate synthetic MEG.
3. `prepare_spectral_subject()` prepares fixed local responses and transforms
   targets once before fitting. The learned-filter-dependent response still
   runs during training.

`training/training.py` contains `train_filter()`. It receives its training
subjects, creates a fresh MLP and Adam optimizer, and returns the fitted model
and loss history. It does not choose held-out subjects, rank configurations,
write run folders, or generate reports.

Supporting functions stay in `helpers.py` so the main procedures show the
scientific steps. Training helpers group fit/protocol validation, candidate
catalogs, subject splits and nested preparation, run status and logging, nested
records, and file IO. Analysis helpers group loading, verification, plot-input
preparation, table rows, and summary formatting.

The main nested loop is commented in six steps: prepare splits, compare
candidates on inner folds, select settings, fit a fresh outer model, evaluate
the outer test subjects, and save evidence. Its candidate and inner-fold loops
remain visible. `train_filter()` similarly keeps scoring, differentiation,
updating, and loss-history recording together; helpers own validation details.

The training arithmetic is unchanged: CPU float64, a declared seed reset just
before model construction, one full-batch Adam update per epoch, and loss equal
to one minus the mean subject spectral correlation. Each subject score averages
regional correlations. The spectral transformation remains magnitude,
zero-padded `[1,2,5,2,1]/11` smoothing, square root with a `1e-12` floor, and
frequency demeaning. Histories record loss before each optimizer update.

## One experiment entry point

```python
from spectrome.mlp.training.run import run_experiment

run_dir = run_experiment(
    "results/experiments/my_run",
    hidden_sizes=(32,), activation="tanh",
    epochs=500, learning_rate=0.001, seed=7,
)
```

With no nested protocol, this runs a fixed configuration through the
leave-one-subject-out loop in `training/loocv.py`. Each fold trains on the other
subjects and evaluates the held-out subject after the final fixed epoch.

`training/run.py` contains the short drivers. `run_experiment()` follows the
preparation, cross-validation, and analysis steps. `training/helpers.py` owns
input validation, cache IO, logs, saved status, and completed-run checks. It refuses an existing output folder. `create_run_record()`
in `training/helpers.py` only builds metadata; it does not train a model.

`run_experiments()` is the batch entry point. It reads
`training/training_runs.json`, which lists the fixed LOOCV configurations. Runs 16 and 17 add wider and deeper
variants of Run 13, respectively. Runs 18 and 19 test shallower and narrower
variants with the same training settings:

```bash
python -m spectrome.mlp.training.run
```

This command skips complete matching runs and starts missing runs. Importing
the package does not start the queue.

The eight `basic_mlp_*_tau_e` entries match the frequency-only configurations
with the highest saved mean held-out correlations (18, 19, 13, 12, 15, 16,
14, and 17, in rank order). The suffix identifies the conditioned run.
Pair each subject's held-out score with its score from the corresponding
frequency-only run. Because the ranking used this cohort, the comparison is
exploratory.

For the agreed five-by-five nested evaluation, use the explicit command:

```bash
python -m spectrome.mlp.training.run \
  --protocol spectrome/mlp/training/nested_protocol.json \
  --cache-source results/cache/cohort_training_v2.pt \
  --run-dir results/experiments/nested_fivefold_six_candidates
```

The protocol selects runs 6, 10, 12, 13, 14, and 15 from the existing catalog,
with split seed 1701 and training seed 7. It requires 155 fits: 150 inner fits
and five outer refits. The declared contrast is selected MLP versus analytical.
Choose a new output folder for each launch. All three command arguments are
required together; an incomplete nested command fails before training. With no
arguments, the module retains the historical fixed-configuration batch behavior.

## Nested cross-validation uses the same fitter

Pass a nested protocol to the same `run_experiment()` function:

```python
protocol = {
    "outer_strategy": "leave_one_subject_out",
    "outer_folds": None,
    "inner_folds": 5,
    "split_seed": 1701,
    "training_seed": 7,
    "candidate_run_ids": ["basic_mlp_6", "basic_mlp_12", "basic_mlp_13", "basic_mlp_15"],
    "declared_comparisons": ["selected_mlp_vs_analytical"],
}

run_dir = run_experiment(
    "results/nested/example",
    cache_source="/path/to/cohort_training_v2.pt",
    protocol=protocol,
)
```

This is an interface example, not an approved production batch. Nested runs
require a saved compatible cache. Their model settings belong in protocol
candidates, not in the fixed-configuration arguments.

`candidate_run_ids` selects entries by `results_dir` name from
`training/training_runs.json`, in the order supplied. Only those configurations
are compared. Each fit starts with fresh weights; saved historical weights are
not loaded. The candidate seeds must match the protocol's `training_seed`.
Unknown or duplicate IDs and conflicting explicit `candidates` are rejected
before a run folder is created.

For a separate configuration file, pass `training_runs_path="/path/to/runs.json"`
to `run_experiment()`. In a `run_experiments(config_path)` batch, candidate IDs
refer to entries in that same file. Explicit `candidates` remain available for
standalone configurations. The run's `config.json` saves the expanded candidate
settings and IDs; analysis uses that snapshot and does not reread the queue.

Nested cross-validation is a model-selection and evaluation procedure that
requires repeated calls to the unchanged fitter. It is grouped with the run
procedures because it determines which subjects each fit receives.
`training/nested_cv.py` selects settings using inner validation subjects drawn
only from each outer training set. It trains a fresh model on the entire outer
training set and evaluates the outer test subjects. Every fit calls the same
`train_filter()` function. Selection uses pooled mean raw subject correlation,
with equal subject weight; the first declared candidate wins an exact tie.
Split seeds and training seeds are separate.

Every candidate's model and training settings are checked before the run folder
is created. All outer splits must support the requested inner fold count before
the first fit. Cache checks require agreement between frequencies in Hz, angular
frequencies, and each subject's cached graphs; they also check subject IDs,
parameter snapshots, region indices, graph dimensions, and finite inputs. These
checks do not independently establish the recorded subject alignment.

Nested checkpoint and prediction writing lives in training helpers. The main
loop retains inner fitting, candidate selection, outer refitting, and held-out
evaluation. Progress logs identify the outer fold, candidate, inner fold, and
refit; loss is logged at the first, last, and every hundredth epoch. Both run
types record the Git revision, working-tree status, Torch version, thread count,
device, and precision.

Nested evaluation requires new inner fits and outer refits. Historical results
cannot become nested results through post-processing. No full nested cohort
experiment has run. Earlier configuration choices used this cohort, so nested
evaluation cannot make it untouched. Fixed SGM parameters were fitted using MEG;
this is not a structure-only prediction claim.

## Analysis API

```python
from spectrome.mlp.analysis import analyze_run

outputs = analyze_run("results/experiments/my_run")
```

The same API handles nested folders. `analyze_run()` loads through helpers and
selects `_write_loocv_report()` or `_write_nested_report()` to format the saved
results. These are internal report writers, not separate training or evaluation
runs. `analysis.py` coordinates tables, figures, and reports; helpers build the
row collections and summary text. `plots.py` has named functions for training
curves, held-out scores, cohort spectra, and subject figures. Normalized spectra and correlation describe
shape, not calibrated absolute power. Sample-SD bands describe variation across
subjects, not confidence intervals.

Nested reports include held-out scores, normalized spectra across subjects and
by region, per-subject spectra and filters, and outer-refit loss curves. Each
outer refit contributes one loss curve, even when several subjects share its
test fold. A mean curve is shown only when all epoch grids match. Outer subject
plots follow the source cohort order; inner validation scores are not plotted
as final evaluation results.

`analysis/helpers.py` owns data loading for both reports and statistical
comparisons, including configuration, cache, checkpoints, and score tables. It reads checkpoints and
replays predictions without fitting or changing weights. Analysis and queue
skipping share these checks: files, subject membership, selected settings,
seeds, predictions, summaries, and statistics must agree. Invalid runs fail
before reports or tables are rewritten. There is no automatic repair of saved
scientific evidence or automatic resume of incomplete runs.

Statistical comparisons use saved scores and require no training:

```python
from spectrome.mlp.analysis.statistics import (
    compare_saved_run_to_analytical, compare_saved_runs,
)

comparison = compare_saved_run_to_analytical(
    "results/experiments/basic_mlp_12", contrast="run12_vs_analytical",
)
comparison = compare_saved_runs(
    "results/experiments/basic_mlp_12",
    "results/experiments/basic_mlp_6", contrast="run12_vs_run6",
)
```

Each subject contributes its mean regional r, transformed with Fisher's
`atanh`, to a two-sided paired t-test. Pairs are matched by subject ID. These
retrospective tests are exploratory: configuration choices used this cohort,
and cross-validation training sets overlap.

### LOOCV ranking and baseline comparisons

From the repository root, generate the descriptive ranking and the dated
16-model comparison using the saved runs:

```bash
python -m spectrome.mlp.analysis.loocv_statistics ranking
python -m spectrome.mlp.analysis.loocv_statistics snapshot --snapshot-id 2026-11-14-runs-0-15
```

Both commands default to `basic_mlp_0` through `basic_mlp_15`. Use
`--run-ids RUN [RUN ...]` to declare a different set of completed runs and
`--reference-run RUN` if the list omits the default reference, `basic_mlp_1`.
The reference supplies the common analytical scores. The analysis validates
the saved cache and replays the checkpoints. A historical cache with an older
forward-source hash must match the reference cache exactly in all other fields
and pass the same checkpoint replay.

The outputs are under `results/analysis/loocv-vs-analytical/`. The ranking
command refreshes `ranking.csv` with subject-level means, sample SDs, paired
gains and improvement counts. Each snapshot stores `comparisons.csv` and
`family.json` in its own folder. The family is one two-sided paired Fisher-z
test per listed MLP against the analytical filter, with Bonferroni applied
across those tests. The 95% Fisher-z intervals are unadjusted. Use a new
snapshot ID if the run list or saved evidence changes. Updating the ranking
leaves existing snapshots available to reproduce reports.

`statistics.py` defines the paired test and correction. `loocv_statistics.py`
selects the saved runs and exports the results. The packet builder in
`artifacts/results_packet/` formats one finished snapshot for reading.

## Checks

Use the project's `spectrome` environment:

```bash
python -m pytest spectrome/tests -q
```

Tests cover seeded training behavior, graph and spectrum parity, subject
isolation, nested selection, checkpoint loading, queue handling, statistical
comparisons, and saved-result consistency.

The historical presentation collector is tracked at
`spectrome/tests/historical_evidence.py`, beside its reference parity checks.
Presentation outputs remain ignored. To explicitly regenerate historical
evidence into a separate directory, use
`python -m spectrome.tests.historical_evidence /tmp/spectrome-historical-evidence`.
This replays the historical positional pairing; it is separate from MLP training.
