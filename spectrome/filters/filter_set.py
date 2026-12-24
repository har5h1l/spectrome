"""Build the learned filters of a run from its config.

A filter is an ``nn.Module`` whose ``forward(omega, context)`` maps the
angular-frequency grid [F] to one complex kernel value per frequency.
``context`` holds the subject's fitted SGM parameters; only filters that use
``tau_e`` read it.

The config names one filter per slot::

    {"filters": {"graph": {"type": "mlp", ...}, "local": {"type": "analytical"}}}

An ``analytical`` slot builds nothing and gives None, and the forward model
then uses the subject's own kernel.
"""

from torch import nn

from .correction import CorrectionFilter
from .gamma import GammaFilter, gamma_kernel
from .mlp import FeMLP
from .per_bin import PerBinFilter

SLOTS = ("graph", "local")
FILTER_OPTIONS = {
    "analytical": set(),
    "shared": set(),
    "gamma": {"init", "learn"},
    "per_bin": {"init", "form"},
    "mlp": {"hidden_sizes", "omega_scale", "activation", "tau_e_conditioned", "harmonics", "form"},
}
MLP_DEFAULTS = {"activation": "tanh", "tau_e_conditioned": False, "harmonics": 0}


class FilterSet(nn.Module):
    """The learned filters of one fit, by slot.

    ``forward(omega, context)`` returns ``{"graph": Fe or None, "local": Fe or
    None}``. With ``shared_local``, one MLP output fills both slots.
    """

    def __init__(self, filters, shared_local=False):
        super().__init__()
        self.filters = nn.ModuleDict(filters)
        self.shared_local = shared_local

    def forward(self, omega, context=None):
        values = {slot: self.filters[slot](omega, context) if slot in self.filters else None
                  for slot in SLOTS}
        if self.shared_local:
            values["local"] = values["graph"]
        return values


def build_filters(config, omega=None):
    """Build the ``FilterSet`` of a config; ``omega`` is needed only by ``per_bin``."""
    slots = normalize_config(config)
    filters = {slot: build_filter(options, omega) for slot, options in slots.items()
               if options["type"] not in {"analytical", "shared"}}
    if not filters:
        raise ValueError("at least one target needs a learned filter")
    return FilterSet(filters, shared_local=slots["local"]["type"] == "shared")


def build_filter(options, omega):
    """Build one learned filter at its starting values."""
    options = dict(options)
    kind, form = options.pop("type"), options.pop("form", "free")
    if kind == "gamma":
        return GammaFilter(**options)
    if kind == "per_bin":
        if omega is None:
            raise ValueError("per_bin needs the frequency grid; pass omega to build_filters")
        # A free filter starts at the kernel in init; a correction resets its values to zero.
        start = {**GammaFilter.DEFAULTS, **options.get("init", {})}
        network = PerBinFilter(omega, gamma_kernel(omega, start["shape"], start["tau"], start["gain"]))
    else:
        network = FeMLP(**options)
    return CorrectionFilter(network) if form == "correction" else network


def normalize_config(config):
    """Return the options of both slots with the defaults filled in.

    Check slot, type and option names; the filter classes check their values.
    ``form`` is kept only for a correction, so a config without it is free.
    """
    if set(config) != {"filters"}:
        raise ValueError("model_config must contain only filters")
    unknown = set(config["filters"]) - set(SLOTS)
    if unknown:
        raise ValueError(f"unknown target {sorted(unknown)}; use {SLOTS}")
    slots = {}
    for slot in SLOTS:
        options = dict(config["filters"].get(slot, {"type": "analytical"}))
        kind = options.get("type")
        if kind not in FILTER_OPTIONS:
            raise ValueError(f"unknown filter type {kind!r} for {slot}; use {tuple(FILTER_OPTIONS)}")
        unknown = set(options) - {"type"} - FILTER_OPTIONS[kind]
        if unknown:
            raise ValueError(f"unknown {kind} option {sorted(unknown)} for {slot}")
        if kind == "gamma" and "learn" not in options:
            raise ValueError('a gamma filter must list learn explicitly, e.g. ["tau"]')
        if options.get("form", "free") not in {"free", "correction"}:
            raise ValueError(f"{slot} form must be free or correction")
        if options.get("form") == "free":
            del options["form"]
        if "form" in options and "init" in options:
            raise ValueError("a per_bin correction starts at zero and takes no init")
        slots[slot] = {**MLP_DEFAULTS, **options} if kind == "mlp" else options
    if slots["graph"]["type"] == "shared" or (
            slots["local"]["type"] == "shared" and slots["graph"]["type"] != "mlp"):
        raise ValueError("Only the local slot may share the graph MLP")
    return slots


def learned_options(config):
    """Return the options of each learned slot, graph first."""
    return [options for options in normalize_config(config).values()
            if options["type"] not in {"analytical", "shared"}]


def display_name(config):
    """Name the learned filters in tables, e.g. ``Gamma (τ, gain)`` or ``MLP local``."""
    slots = normalize_config(config)
    names = {slot: _filter_name(options) for slot, options in slots.items()}
    if slots["local"]["type"] == "shared":
        return f"Shared graph/local {names['graph']}"
    if slots["graph"]["type"] == "analytical":
        return f"{names['local']} local"
    if slots["local"]["type"] == "analytical":
        return names["graph"]
    return f"{names['graph']} + {names['local']} local"


def _filter_name(options):
    if options["type"] == "gamma":
        learned = [symbol for name, symbol in (("tau", "τ"), ("gain", "gain"), ("shape", "shape"))
                   if name in options["learn"]]
        return f"Gamma ({', '.join(learned)})"
    name = {"mlp": "MLP", "per_bin": "Per-bin", "analytical": "Analytical", "shared": "Shared"}[options["type"]]
    return f"{name} correction" if options.get("form") == "correction" else name
