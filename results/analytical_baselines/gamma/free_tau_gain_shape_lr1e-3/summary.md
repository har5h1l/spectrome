# analytical_baselines/gamma/free_tau_gain_shape_lr1e-3

Filter: Gamma (τ, gain, shape).

Leave-one-subject-out over 36 subjects. 5000 epochs, Adam learning rate 0.001, seed 7.

Model settings: `{"filters": {"graph": {"init": {"gain": 1.0, "shape": 2.0, "tau": 0.01}, "learn": ["tau", "gain", "shape"], "type": "gamma"}, "local": {"type": "analytical"}}}`.

| Held-out measure | Value |
| --- | --- |
| Mean analytical r | 0.852393 |
| Mean learned r | 0.853437 |
| Mean gain | +0.001044 |
| Median gain | +0.002783 |
| Subjects improved | 22/36 |
| Folds that end more than 1% above their lowest loss | 0/36 |
| Mean training gain | +0.001968 |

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

Tables: [subject_scores](tables/subject_scores.csv), [region_scores](tables/region_scores.csv), [training_history](tables/training_history.csv), [filter_values](tables/filter_values.csv). Settings and provenance: [config.json](config.json).
