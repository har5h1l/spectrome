# Nested evaluation summary

Run: `nested_fivefold_six_20261024_v1`.

Outer evaluation: 36 subject predictions across 5 folds.
Inner selection: 5 balanced subject folds per outer fold.
Candidates are ranked by the pooled mean raw subject spectral correlation. Each subject has equal weight. The first declared candidate wins an exact tie.

| Outer measure | Value |
|---|---:|
| Mean analytical r | 0.852393 |
| Mean selected MLP r | 0.862390 |
| Mean raw-r difference | 0.009996 |

## Selected configurations

| Candidate | Outer subjects |
|---|---:|
| `basic_mlp_6` | 0 |
| `basic_mlp_10` | 0 |
| `basic_mlp_12` | 22 |
| `basic_mlp_13` | 14 |
| `basic_mlp_14` | 0 |
| `basic_mlp_15` | 0 |

Outer predictions are evaluated once after selection and fresh refitting. Inner scores are selection evidence; outer scores are evaluation evidence.
The cohort has already informed prior model choices, and fitted SGM parameters come from MEG, so nested evaluation does not create an untouched cohort or establish structure-only prediction.

Across-subject means weight subjects equally. Correlations describe spectral shape, not calibrated absolute power.

## Declared comparisons

- `selected_mlp_vs_analytical`: n=36, t(35)=4.132120335677118, unadjusted p=0.000212665; exploratory because outer training sets overlap.

## Saved tables

- [Outer subject scores](tables/outer_subject_scores.csv)
- [Candidate selection and inner means](tables/candidate_selection.csv)
- [Inner subject scores](tables/inner_subject_scores.csv)
- [Outer-refit training histories](tables/outer_refit_history.csv)
- [Versioned result record](nested_results.json)
- [Configuration and provenance](config.json)

## Figures

- [Outer-refit loss curves](figures/summary/training_curves.png): one curve per outer model; a mean is shown only when epoch grids match.
- [Held-out scores](figures/summary/held_out_scores.png): paired scores and subject differences.
- [Across-subject spectra](figures/summary/spectra_across_subjects.png): normalize each region, average regions within each subject, then show mean ± one sample SD across subjects. The bands describe subject variation, not confidence intervals.
- [Regional spectra](figures/summary/spectra_by_region.png): the same summary for each region.
- [Subject figures](figures/subjects/): spectra and filter magnitude/phase for every subject.
