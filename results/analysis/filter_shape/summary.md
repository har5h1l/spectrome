# Saved graph filter shapes and harmonic content

The [filter-shape plot](filter_shapes.png) overlays the small, medium and
large frequency-only MLPs, both per-bin fits and the analytical kernel. The
MLP and analytical curves use the 0.1 Hz grid from 2 to 45 Hz. Per-bin dots
show the 40 fitted frequencies. The top panel shows mean magnitude and
the analytical sample SD. The bottom panel shows the unwrapped phase of
the mean complex response. Shading from 30 to 45 Hz marks the gamma band.

| Graph filter | Mean non-DC energy above k = 8 | Range across 36 subjects |
| --- | ---: | ---: |
| Analytical | 0.48% | 0.07–1.37% |
| Per-bin, LR 0.001 | 38.49% | 33.29–41.62% |
| Per-bin, LR 0.001 minus analytical | 41.67% | 34.53–46.89% |
| Per-bin, LR 0.01 | 18.55% | 16.52–21.17% |
| Per-bin, LR 0.01 minus analytical | 18.90% | 17.01–21.55% |

The "minus analytical" rows apply the same measure to each fold's per-bin
response minus the held-out subject's analytical kernel: the part the
per-bin fit adds. They are within a few points of the full-response rows.
Bin-to-bin variation in an unconstrained per-bin fit also appears as
high-mode energy, so these shares do not by themselves argue for K above 8.

The [harmonic plot](harmonic_energy.png) shows mean energy by cosine mode.
The calculation applies an orthonormal DCT-I to each complex response on
the 40 equally spaced frequencies between 2 and 45 Hz, with half weight
for the two endpoints. Mode energy sums the squared real and imaginary
coefficients. The reported share excludes the constant mode. The
[per-fold table](per_fold_harmonics.csv) reports the fraction above mode
8 for the full response and the deviation, alongside each subject's analytical value. The [mode table](harmonic_energy.csv)
reports the across-subject mean and sample SD per mode.

The per-bin fits carry more energy at short frequency scales than the
analytical kernel. This measures the saved graph responses in a cosine
basis over the observed interval. The planned MLP receives sine and cosine
inputs on `x = f / 45`, and its nonlinear layers can generate additional
frequencies. The diagnostic leaves the effect of K4 and K8 on held-out
correlation and gamma misfit open.

```bash
python -m spectrome.learning.analysis.filter_shape
```
