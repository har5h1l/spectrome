# Analytical baselines

The ladder relaxes the graph kernel while retaining the subject's analytical
local kernel. The six gamma runs learn a shared time constant, then add
gain, then also free shape. The two per-bin runs fit free complex values at
the 40 measured frequencies. Each setting uses both learning rates over
36 LOOCV folds.

The best per-bin result reached mean correlation 0.8653, compared with
0.8524 for the analytical baseline. The
[ladder report](../analysis/analytical_baselines/ladder/report.md) compares all
eight runs by score, frequency band and filter shape.
