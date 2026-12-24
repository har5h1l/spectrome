"""Learnable excitatory kernels for the SGM, independent of training.

Each filter maps angular frequency w (radians per second) to one complex value.

| Config type | Class | Equation | Learned |
| --- | --- | --- | --- |
| ``analytical`` | none | (1 + i w tau_e)^-2, with the subject's fitted tau_e | nothing |
| ``gamma`` | ``GammaFilter`` | gain (1 + i w tau)^-shape | any of tau, gain, shape |
| ``per_bin`` | ``PerBinFilter`` | a_j + i b_j at frequency bin j | every a_j and b_j |
| ``mlp`` | ``FeMLP`` | MLP(w / scale), optionally with sine and cosine inputs or tau_e | the weights |
| ``shared`` | none | the graph MLP's output, used in the local slot | nothing more |

``form = "correction"`` turns ``per_bin`` or ``mlp`` into the change ``delta``
in F_analytical (1 + delta), which starts at zero (``CorrectionFilter``).

A run fills two slots: ``graph`` (graph propagation) and ``local`` (``Hed`` and
``Heid``). ``FilterSet`` holds the learned filters of one fit. This package
imports nothing else from the repository, so the forward model can use it.
"""

from .correction import CorrectionFilter
from .filter_set import FilterSet, build_filters, display_name, learned_options, normalize_config
from .gamma import GammaFilter, gamma_kernel
from .mlp import FeMLP
from .per_bin import PerBinFilter
