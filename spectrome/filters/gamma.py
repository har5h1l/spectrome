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
    anything omitted uses ``DEFAULTS``. ``learn`` lists which of them train.
    The log (``log_tau``, ``log_gain``, ``log_shape``) keeps each value positive
    without clamping. A learned value is an ``nn.Parameter``; a fixed one is a
    buffer.
    """

    DEFAULTS = {"tau": 0.01, "gain": 1.0, "shape": 2.0}

    def __init__(self, init=None, learn=("tau",)):
        super().__init__()
        values = {**self.DEFAULTS, **(init or {})}
        if set(values) != set(self.DEFAULTS) or not set(learn) <= set(self.DEFAULTS):
            raise ValueError(f"unknown gamma value; use {tuple(self.DEFAULTS)}")
        if not learn or len(set(learn)) != len(learn):
            raise ValueError("learn must name at least one of tau, gain, shape, without a duplicate")
        for name, value in values.items():
            if not 0 < value < math.inf:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
            log_value = torch.log(torch.tensor(value, dtype=torch.float64))
            if name in learn:
                self.register_parameter(f"log_{name}", nn.Parameter(log_value))
            else:
                self.register_buffer(f"log_{name}", log_value)

    def forward(self, omega, context=None):
        return gamma_kernel(omega, torch.exp(self.log_shape), torch.exp(self.log_tau),
                            torch.exp(self.log_gain))
