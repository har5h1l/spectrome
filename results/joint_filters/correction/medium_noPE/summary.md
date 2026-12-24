# Run summary

Run: `joint_filters/correction/medium_noPE`.

LOOCV: 36 subjects; 5000 fixed epochs; seed 7.
Model settings: `{"filters": {"graph": {"activation": "tanh", "form": "correction", "harmonics": 0, "hidden_sizes": [128, 128, 128], "omega_scale": 282.7433388230814, "tau_e_conditioned": false, "type": "mlp"}, "local": {"activation": "tanh", "form": "correction", "harmonics": 0, "hidden_sizes": [128, 128, 128], "omega_scale": 282.7433388230814, "tau_e_conditioned": false, "type": "mlp"}}}`. Adam learning rate: 0.0003.

| Held-out measure | Value |
|---|---:|
| Mean analytical r | 0.852393 |
| Mean MLP correction + MLP correction local r | 0.860149 |
| Mean difference (MLP correction + MLP correction local − analytical) | 0.007755 |
| Median difference | 0.007500 |
| Subjects improved | 29/36 |

Each score is the mean spectral correlation over the subject's observed regions. The seven fitted SGM parameters stay fixed. This evaluates filter transfer conditional on those supplied fitted parameters.

## Figures

- [Held-out scores](figures/summary/held_out_scores.png): A, paired scores; B, identity comparison with equal axes; C, subject differences.
- [Training curves](figures/summary/training_curves.png): gray fold curves and black mean; loss is measured before each optimizer step.
- [Across-subject spectra](figures/summary/spectra_across_subjects.png): normalize each regional spectrum, average regions within each subject, then show the mean ± one sample SD across subjects (equal subject weights).
- [Regional spectra](figures/summary/spectra_by_region.png): each observed region separately, with mean ± one sample SD across subjects. Both summaries show MEG, analytical and held-out MLP correction + MLP correction local shapes, not absolute power; bands describe subject variation, not confidence intervals.
## Saved data

- [Subject scores](tables/subject_scores.csv)
- [Region scores and model-node indices](tables/region_scores.csv)
- [Training history](tables/training_history.csv)
- [Complex filter values](tables/filter_values.csv)
- [Configuration and original training-source hashes](config.json)

- [Dense MLP filter values](tables/dense_filter_values.csv)
