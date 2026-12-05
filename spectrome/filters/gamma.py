"""Gamma-family excitatory kernel and the learnable filter built on it."""

import math

import torch
from torch import nn


def gamma_kernel(omega, shape, scale, gain=1.0):
    """Gamma-family kernel ``gain * (1 + i*omega*scale)^-shape``, complex128.

    ``omega`` is angular frequency in radians/second, ``scale`` is the time
    constant in seconds, ``shape`` sets the high-frequency decay, and ``gain``
    scales the whole response. ``shape=2, scale=tau_e, gain=1`` is the SGM's
    analytical excitatory kernel. Arguments may be floats or tensors; gradients
    reach any tensor argument.

    The kernel is written as ``scale^-shape / (i*omega + 1/scale)^shape``, the
    SGM's own form. A Python integer ``shape`` uses an exact integer power, so
    the shape-2 kernel reproduces the original code to the last bit. A tensor
    ``shape`` (a learned value) uses the general real power.
    """
    omega = torch.as_tensor(omega, dtype=torch.float64)
    scale = torch.as_tensor(scale, dtype=torch.float64, device=omega.device)
    gain = torch.as_tensor(gain, dtype=torch.float64, device=omega.device)
    if not torch.is_tensor(shape) and float(shape).is_integer():
        shape = int(shape)
    else:
        shape = torch.as_tensor(shape, dtype=torch.float64, device=omega.device)
    return gain * (1 / scale**shape) / (1j * omega + 1 / scale) ** shape


class GammaFilter(nn.Module):
    """A gamma kernel with chosen values learned, stored as logs.

    ``init`` gives the starting ``tau`` (seconds), ``gain`` and ``shape``;
    anything omitted starts at tau 0.01, gain 1, shape 2. ``learn`` lists which
    of them train. Each value is stored as its log (``log_tau``, ``log_gain``,
    ``log_shape``), which keeps it positive without clamping. A learned value
    is an ``nn.Parameter``; a fixed one is a buffer. The filter reads no
    subject values, so one call serves every subject.
    """

    VALUES = ("tau", "gain", "shape")
    DEFAULTS = {"tau": 0.01, "gain": 1.0, "shape": 2.0}
    context_keys = ()

    def __init__(self, init=None, learn=("tau",)):
        super().__init__()
        init = self.resolve_init(init)
        learn = tuple(learn)
        self._checked(dict.fromkeys(learn), "learn")
        if len(set(learn)) != len(learn):
            raise ValueError("learn lists a value twice (duplicate)")
        if not learn:
            raise ValueError("learn must name at least one of tau, gain, shape")
        for name, value in init.items():
            log_value = torch.log(torch.tensor(value, dtype=torch.float64))
            if name in learn:
                self.register_parameter(f"log_{name}", nn.Parameter(log_value))
            else:
                self.register_buffer(f"log_{name}", log_value)

    @classmethod
    def resolve_init(cls, init=None):
        """Return validated float starting values, filling in the defaults."""
        values = {**cls.DEFAULTS, **cls._checked(init or {}, "init")}
        for name, value in values.items():
            if isinstance(value, bool) or not 0 < float(value) < math.inf:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        return {name: float(value) for name, value in values.items()}

    @classmethod
    def _checked(cls, values, label):
        unknown = set(values) - set(cls.VALUES)
        if unknown:
            raise ValueError(f"{label} has unknown values {sorted(unknown)}; "
                             f"use {cls.VALUES}")
        return values

    def forward(self, omega, context=None):
        return gamma_kernel(omega, torch.exp(self.log_shape), torch.exp(self.log_tau),
                            torch.exp(self.log_gain))
