# Held-out misfit by frequency band

Generated 2026-12-05 by `python -m spectrome.learning.analysis.band_error` from
saved held-out predictions (no retraining). Tables: `bands.csv` (per run and
band), `per_frequency.csv`; figure: `per_frequency.png`.

**Method.** After the loss transform (magnitude, five-bin smoothing, square
root, demeaning) and unit-norm scaling, each region's misfit splits exactly as
`1 - r = sum_f (x_f - y_f)^2 / 2`. Each frequency's term is averaged over
regions and then over the 36 held-out subjects, and summed within bands (delta
2–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz; edges go to the higher
band). For every subject in every run, the terms add up to the saved `1 - r`
to within 1e-10, and all runs share the same analytical baseline.

## Analytical baseline (mean 1 - r = 0.1476)

| Band | Bins | Misfit | Share of total | Misfit per bin |
| --- | --- | --- | --- | --- |
| Delta | 2 | 0.0170 | 11.5% | 0.0085 |
| Theta | 4 | 0.0224 | 15.2% | 0.0056 |
| Alpha | 4 | 0.0267 | 18.1% | 0.0067 |
| Beta | 16 | 0.0561 | 38.0% | 0.0035 |
| Gamma | 14 | 0.0254 | 17.2% | 0.0018 |

The two highest bins (43.9 and 45 Hz) hold 0.0095 of the gamma band's 0.0254.
The two lowest bins (delta) hold 0.0170. Both are at the ends of the grid, where
the five-bin smoothing pads with zeros, so part of this is likely an edge effect
of the transform. This is not tested.

## Misfit reduction vs analytical, by band

Positive means less misfit than analytical. Counts are subjects whose band
misfit fell. The two learning rates of R2b and R3 give the same numbers to
three digits, so one row stands for both.

| Run | Delta | Theta | Alpha | Beta | Gamma |
| --- | --- | --- | --- | --- | --- |
| R2a cohort τ, lr 1e-3 | +0.0007 (25) | −0.0031 (10) | −0.0069 (18) | −0.0007 (30) | −0.0019 (5) |
| R2a cohort τ, lr 1e-2 | +0.0008 (27) | −0.0034 (10) | −0.0035 (18) | +0.0030 (29) | −0.0019 (6) |
| R2b τ and gain, both rates | +0.0009 (24) | −0.0019 (12) | +0.0013 (27) | +0.0015 (25) | −0.0007 (8) |
| R3 generalized, both rates | +0.0008 (24) | −0.0017 (13) | +0.0013 (27) | +0.0014 (25) | −0.0007 (8) |
| R4 per-bin, lr 1e-3 | +0.0016 (25) | +0.0007 (21) | +0.0018 (26) | +0.0035 (29) | +0.0023 (34) |
| R4 per-bin, lr 1e-2 | +0.0018 (27) | +0.0013 (24) | +0.0023 (27) | +0.0040 (29) | +0.0035 (33) |
| MLP 5×128, lr 3e-4 (old run 13) | +0.0019 (27) | +0.0010 (22) | +0.0021 (27) | +0.0055 (33) | −0.0008 (13) |
| MLP 5×128, lr 1e-3 (old run 12) | +0.0016 (24) | +0.0008 (19) | +0.0014 (26) | +0.0051 (31) | −0.0008 (17) |
| MLP 5×64 + τe input, lr 3e-4 | +0.0020 (30) | +0.0015 (20) | +0.0043 (32) | +0.0076 (35) | −0.0005 (16) |

## Findings (descriptive, no significance tests)

- **The high frequencies do not carry the most misfit in this measure.**
  Gamma holds 17% of the analytical misfit with 35% of the bins, and the lowest
  misfit per bin. Within this loss, which compares the square root of power
  after demeaning, low-power high frequencies weigh little. Anil's observation
  may refer to a different scale, such as log power or the plotted spectra.
  This is worth asking.
- **The MLPs improve beta most** (51–63% of their total gain) and make gamma
  slightly worse on average (13–17 of 36 subjects improve there).
- **The per-bin filter improves every band, including gamma** (33–34 of 36
  subjects), with the largest gamma change in the top bins.
- The gamma-family rungs move misfit between bands without reducing it in
  gamma.

Reading (interpretation, not tested): a graph-term filter can reduce gamma-band
misfit, because per-bin does. The MLP does not, which fits Anil's point that a
small tanh MLP on raw frequency favours smooth, low-frequency structure. So
this result supports a positional encoding for the graph MLP, alongside the
local-filter idea. It does not show that the remaining error lives in the local
filter.

Limits: single seed, exploratory runs chosen on this cohort, scores conditional
on MEG-fitted SGM parameters, and shares describe the smoothed spectra.
