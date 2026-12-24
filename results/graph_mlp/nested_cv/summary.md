# graph_mlp/nested_cv

Filter: nested CV, selected MLP.

Nested cross-validation: 5 outer folds with 5 inner folds each. Inner validation scores choose the candidate; the outer subjects are predicted once, after refitting. Earlier runs on this cohort informed the candidate list, so the cohort is not untouched.

| Candidate | Held-out subjects predicted with it |
| --- | --- |
| `graph_mlp/sweep/h32_tanh_e500_lr1e-3` | 0 |
| `graph_mlp/sweep/h32x2_tanh_e500_lr1e-3` | 0 |
| `graph_mlp/sweep/h128x5_tanh_e5000_lr1e-3` | 22 |
| `graph_mlp/sweep/h128x5_tanh_e5000_lr3e-4` | 14 |
| `graph_mlp/sweep/h32_tanh_e5000_lr3e-4` | 0 |
| `graph_mlp/sweep/h32x2_tanh_e5000_lr3e-4` | 0 |

Declared test, selected_mlp_vs_analytical: paired Fisher z, n = 36, t(35) = 4.1321, unadjusted p = 0.000213. Exploratory, because outer training sets overlap.

| Held-out measure | Value |
| --- | --- |
| Mean analytical r | 0.852393 |
| Mean learned r | 0.862390 |
| Mean gain | +0.009996 |
| Median gain | +0.012114 |
| Subjects improved | 31/36 |
| Folds that end more than 1% above their lowest loss | 1/5 |

Each score is the mean spectral correlation over the subject's regions. The seven fitted SGM parameters come from the same MEG data and stay fixed. Scores describe spectral shape, not power.

![held_out_scores](figures/summary/held_out_scores.png)

Scores of each subject, and gains over the analytical model from smallest to largest.

![spectra_across_subjects](figures/summary/spectra_across_subjects.png)

Regions are averaged within each subject; bands are one SD over subjects.

![learned_filters](figures/summary/learned_filters.png)

Filters used for the held-out subjects.

![spectra_by_region](figures/summary/spectra_by_region.png)

Share of 1 − r at each region and frequency, averaged over subjects.

![training_curves](figures/summary/training_curves.png)

Loss of each fold as a running median over 1% of the epochs, which hides brief spikes. Dots show the loss of the final weights.

Tables: [outer_subject_scores](tables/outer_subject_scores.csv), [candidate_selection](tables/candidate_selection.csv), [inner_subject_scores](tables/inner_subject_scores.csv), [training_history](tables/training_history.csv), [inner_training_history](tables/inner_training_history.csv), [dense_filter_values](tables/dense_filter_values.csv). Settings and provenance: [config.json](config.json).
