# Run summary

Run: `gamma/generalized/lr1e-3`.

LOOCV: 36 subjects; 5000 fixed epochs; seed 7.
Model settings: `{"filters": {"graph": {"init": {"gain": 1.0, "shape": 2.0, "tau": 0.01}, "learn": ["tau", "gain", "shape"], "type": "gamma"}, "local": {"type": "analytical"}}}`. Adam learning rate: 0.001.

| Held-out measure | Value |
|---|---:|
| Mean analytical r | 0.852393 |
| Mean Gamma (τ, gain, shape) r | 0.853437 |
| Mean difference (Gamma (τ, gain, shape) − analytical) | 0.001044 |
| Median difference | 0.002783 |
| Subjects improved | 22/36 |

Each score is the mean spectral correlation over the subject's observed regions. The seven fitted SGM parameters and local analytical filter stay fixed. This evaluates filter transfer conditional on those supplied fitted parameters.

## Figures

- [Held-out scores](figures/summary/held_out_scores.png): A, paired scores; B, identity comparison with equal axes; C, subject differences.
- [Training curves](figures/summary/training_curves.png): gray fold curves and black mean; loss is measured before each optimizer step.
- [Across-subject spectra](figures/summary/spectra_across_subjects.png): normalize each regional spectrum, average regions within each subject, then show the mean ± one sample SD across subjects (equal subject weights).
- [Regional spectra](figures/summary/spectra_by_region.png): each observed region separately, with mean ± one sample SD across subjects. Both summaries show MEG, analytical and held-out Gamma (τ, gain, shape) shapes, not absolute power; bands describe subject variation, not confidence intervals.
- [Subject figures](figures/subjects/): spectra and filter magnitude/phase for every subject. Spectra use the first, middle and last observed rows (zero-based). Magnitude, smoothing, square root, demeaning and unit norm produce the displayed shape; these are not absolute power spectra. Filter phase is unwrapped, and the analytical filter uses the held-out subject's fixed tau_e.

## Saved data

- [Subject scores](tables/subject_scores.csv)
- [Region scores and model-node indices](tables/region_scores.csv)
- [Training history](tables/training_history.csv)
- [Complex filter values](tables/filter_values.csv)
- [Configuration and original training-source hashes](config.json)
