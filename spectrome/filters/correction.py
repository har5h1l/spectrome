"""A learned complex correction to the subject's analytical excitatory kernel."""

import torch
from torch import nn

from .gamma import gamma_kernel


class CorrectionFilter(nn.Module):
    """Filter values ``F_analytical * (1 + delta)``.

    ``F_analytical`` is the shape-2 gamma kernel at the subject's fitted
    ``tau_e``, read from ``context``: one scalar, or a column [S, 1] that gives
    one kernel per subject [S, F]. ``delta`` is a filter module that returns
    one complex value per frequency, shared by all subjects. The builder starts
    it at exactly zero, so training starts at the analytical model.
    """

    def __init__(self, delta):
        super().__init__()
        self.delta = delta
        self.context_keys = tuple(dict.fromkeys(("tau_e", *delta.context_keys)))

    def forward(self, omega, context=None):
        if context is None or context.get("tau_e") is None:
            raise ValueError("a correction filter requires the subject's tau_e")
        delta = self.delta(omega, context)
        omega = torch.as_tensor(omega, dtype=torch.float64, device=delta.device)
        tau_e = torch.as_tensor(context["tau_e"], dtype=torch.float64, device=delta.device)
        return gamma_kernel(omega, 2, tau_e) * (1 + delta)
