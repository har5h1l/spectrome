"""Filter contract, the filter registry, ``FilterSet`` and ``build_filters``.

A filter is an ``nn.Module`` that maps the whole angular-frequency grid
``omega`` [F] to one complex excitatory-kernel value per frequency [F].
``forward(omega, context=None)`` may read frozen subject values from
``context`` (a mapping such as a subject's fitted SGM parameters); a filter
lists the keys it reads in ``context_keys`` (empty by default), and a filter
with none is evaluated once per epoch for every subject.

Two targets take a filter independently: ``graph`` (the graph-propagation
term) and ``local`` (``Hed`` and ``Heid``). A target set to ``analytical``
builds no module and passes ``None`` to the forward model, which then uses its
cached analytical kernel.

Two config forms build the same ``FilterSet``:

* ``{"filters": {"graph": {"type": ..., ...}, "local": {"type": ...}}}``, and
* the legacy flat form ``{"hidden_sizes", "omega_scale", "activation",
  "tau_e_conditioned"}``, read as ``graph: mlp, local: analytical``.

The legacy form keeps the legacy checkpoint layout (see ``FilterSet``).
"""

from torch import nn

from . import mlp as _mlp
from .gamma import GammaFilter, gamma_kernel
from .per_bin import PerBinFilter

TARGETS = ("graph", "local")
LEGACY_REQUIRED = ("hidden_sizes", "omega_scale")
LEGACY_DEFAULTS = {"activation": "tanh", "tau_e_conditioned": False}
_LEGACY_PREFIX = "filters.graph."


def _build_gamma(options, omega):
    if "learn" not in options:
        raise ValueError("a gamma filter must list learn explicitly, e.g. [\"tau\"]")
    return GammaFilter(init=options.get("init"), learn=options["learn"])


def _build_per_bin(options, omega):
    if omega is None:
        raise ValueError("per_bin needs the frequency grid; pass omega to build_filters")
    start = GammaFilter.resolve_init(options.get("init"))
    return PerBinFilter(omega, gamma_kernel(omega, start["shape"], start["tau"], start["gain"]))


def _build_mlp(options, omega):
    # Look the class up at call time so tests can intercept construction.
    return _mlp.FeGraphMLP(**{key: value for key, value in options.items() if key != "type"})


# type name -> (allowed options besides "type", builder(options, omega))
FILTER_TYPES = {
    "analytical": ((), None),
    "gamma": (("init", "learn"), _build_gamma),
    "per_bin": (("init",), _build_per_bin),
    "mlp": (("hidden_sizes", "omega_scale", "activation", "tau_e_conditioned"), _build_mlp),
}


def normalize_config(config):
    """Return ``{"graph": options, "local": options}``, each with a ``type``.

    Accept either config form. Raise ValueError for an unknown target, type or
    option, or for mixing the two forms. This checks structure only; values are
    checked when the filters are built.
    """
    if "filters" in config:
        if set(config) != {"filters"}:
            raise ValueError("give either a filters config or the flat legacy "
                             "settings (hidden_sizes, ...), not both")
        unknown = set(config["filters"]) - set(TARGETS)
        if unknown:
            raise ValueError(f"unknown target {sorted(unknown)}; use {TARGETS}")
        targets = {target: dict(config["filters"].get(target, {"type": "analytical"}))
                   for target in TARGETS}
    else:
        unknown = set(config) - set(LEGACY_REQUIRED) - set(LEGACY_DEFAULTS)
        if unknown or any(key not in config for key in LEGACY_REQUIRED):
            raise ValueError("model_config must specify hidden_sizes and omega_scale, with "
                             "optional activation and tau_e_conditioned"
                             + (f"; unknown {sorted(unknown)}" if unknown else ""))
        targets = {"graph": {"type": "mlp", **LEGACY_DEFAULTS, **config},
                   "local": {"type": "analytical"}}
    for target, options in targets.items():
        kind = options.get("type")
        if kind is None:
            raise ValueError(f"{target} filter needs a type; use {tuple(FILTER_TYPES)}")
        if kind not in FILTER_TYPES:
            raise ValueError(f"unknown filter type {kind!r} for {target}; "
                             f"use {tuple(FILTER_TYPES)}")
        unknown = set(options) - {"type"} - set(FILTER_TYPES[kind][0])
        if unknown:
            raise ValueError(f"unknown {kind} option {sorted(unknown)} for {target}")
        if kind == "mlp":
            targets[target] = {**LEGACY_DEFAULTS, **options}
    return targets


def _filter_label(options):
    kind = options["type"]
    if kind == "gamma":
        order = ("tau", "gain", "shape")
        learned = ", ".join(("τ" if name == "tau" else name)
                            for name in order if name in options.get("learn", ()))
        return f"Gamma ({learned})"
    return {"mlp": "MLP", "per_bin": "Per-bin", "analytical": "Analytical"}[kind]


def display_name(config):
    """Short plot and report label for the learned filter in either config form.

    The graph filter names the model; a learned local filter alone is labelled
    with "local". Example: ``Gamma (τ, gain)``.
    """
    targets = normalize_config(config)
    if targets["graph"]["type"] != "analytical":
        label = _filter_label(targets["graph"])
        if targets["local"]["type"] != "analytical":
            label += f" + {_filter_label(targets['local'])} local"
        return label
    return f"{_filter_label(targets['local'])} local"


def build_filters(config, omega=None):
    """Build a ``FilterSet`` from either config form.

    ``omega`` is the angular-frequency grid, needed only by ``per_bin``. At
    least one target must have a learned filter.
    """
    targets = normalize_config(config)
    modules = {}
    for target, options in targets.items():
        builder = FILTER_TYPES[options["type"]][1]
        if builder is not None:
            modules[target] = builder(options, omega)
    if not modules:
        raise ValueError("at least one target needs a learned filter; "
                         "both graph and local are analytical")
    return FilterSet(layout="filters" if "filters" in config else "legacy", **modules)


def _context_keys(module):
    # FeGraphMLP predates the contract: it takes tau_e directly. Track B gives
    # it context_keys; until then this is the one place that knows.
    if hasattr(module, "tau_e_conditioned"):
        return ("tau_e",) if module.tau_e_conditioned else ()
    return tuple(module.context_keys)


def _evaluate(module, omega, context):
    if hasattr(module, "tau_e_conditioned"):
        tau_e = None if context is None else context.get("tau_e")
        return module(omega, tau_e) if module.tau_e_conditioned else module(omega)
    return module(omega, context)


class FilterSet(nn.Module):
    """The learned filters of one fit, keyed by target.

    ``forward(omega, context=None)`` returns ``{"graph": Fe or None, "local":
    Fe or None}``, ready for ``predict_spectra``. Analytical targets hold no
    module and give None.

    ``layout`` names the checkpoint format. ``"filters"`` saves every weight
    as ``filters.<target>.<name>``. ``"legacy"`` (built from the flat config)
    saves a single graph MLP's weights under its own names (``network.*``), as
    every checkpoint did before this class existed. ``load_checkpoint_state_dict``
    reads both layouts.
    """

    def __init__(self, layout="filters", graph=None, local=None):
        super().__init__()
        self.layout = layout
        self.filters = nn.ModuleDict({target: module for target, module in
                                      (("graph", graph), ("local", local))
                                      if module is not None})

    @property
    def context_keys(self):
        keys = []
        for module in self.filters.values():
            keys.extend(key for key in _context_keys(module) if key not in keys)
        return tuple(keys)

    @property
    def needs_context(self):
        """True when some filter reads subject values, so each subject needs a call."""
        return bool(self.context_keys)

    def forward(self, omega, context=None):
        return {target: (_evaluate(self.filters[target], omega, context)
                         if target in self.filters else None)
                for target in TARGETS}

    def checkpoint_state_dict(self):
        """Weights in this set's checkpoint layout."""
        state = self.state_dict()
        if self.layout != "legacy":
            return state
        return {key[len(_LEGACY_PREFIX):]: value for key, value in state.items()}

    def load_checkpoint_state_dict(self, state_dict):
        """Load weights saved in either layout."""
        if any(key.startswith("filters.") for key in state_dict):
            return self.load_state_dict(state_dict)
        if self.layout != "legacy":
            raise ValueError("legacy-layout weights (network.* keys) need the flat legacy "
                             "model_config, not a filters config")
        return self.load_state_dict({_LEGACY_PREFIX + key: value
                                     for key, value in state_dict.items()})
