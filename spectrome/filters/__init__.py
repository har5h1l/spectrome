"""Learnable excitatory-kernel filters for the SGM, independent of training.

This package imports nothing else from the repository, so the forward model
can depend on it. Training, data and analysis live in ``spectrome.learning``.
See ``common`` for the filter contract and the config forms.
"""

from .common import (
    FILTER_TYPES, TARGETS, FilterSet, build_filters, display_name, normalize_config,
)
from .gamma import GammaFilter, gamma_kernel
from .mlp import FeGraphMLP
from .per_bin import PerBinFilter

__all__ = ["FILTER_TYPES", "TARGETS", "FeGraphMLP", "FilterSet", "GammaFilter",
           "PerBinFilter", "build_filters", "display_name", "gamma_kernel", "normalize_config"]
