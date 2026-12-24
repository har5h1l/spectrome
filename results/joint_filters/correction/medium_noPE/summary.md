# joint_filters/correction/medium_noPE

Filter: MLP correction + MLP correction local.

Leave-one-subject-out over 36 subjects. 5000 epochs, Adam learning rate 0.0003, seed 7.

Model settings: `{"filters": {"graph": {"activation": "tanh", "form": "correction", "harmonics": 0, "hidden_sizes": [128, 128, 128], "omega_scale": 282.7433388230814, "tau_e_conditioned": false, "type": "mlp"}, "local": {"activation": "tanh", "form": "correction", "harmonics": 0, "hidden_sizes": [128, 128, 128], "omega_scale": 282.7433388230814, "tau_e_conditioned": false, "type": "mlp"}}}`.

| Held-out measure | Value |
| --- | --- |
| Mean analytical r | 0.852393 |
| Mean learned r | 0.860149 |
| Mean gain | +0.007755 |
| Median gain | +0.007500 |
| Subjects improved | 29/36 |
| Folds that end more than 1% above their lowest loss | 4/36 |
| Mean training gain | +0.010974 |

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

Tables: [subject_scores](tables/subject_scores.csv), [region_scores](tables/region_scores.csv), [training_history](tables/training_history.csv), [filter_values](tables/filter_values.csv), [dense_filter_values](tables/dense_filter_values.csv). Settings and provenance: [config.json](config.json).
