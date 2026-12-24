"""A learned complex correction to the subject's analytical excitatory kernel."""

from torch import nn

from .gamma import gamma_kernel
from .mlp import FeMLP


class CorrectionFilter(nn.Module):
    """Filter values ``F_analytical * (1 + delta)``.

    ``F_analytical`` is the shape-2 gamma kernel at the subject's fitted
    ``tau_e`` from ``context``: one scalar, or a column [S, 1] that gives one
    kernel per subject [S, F]. ``delta`` is a filter that returns one complex
    value per frequency, shared by all subjects.
    """

    def __init__(self, delta):
        super().__init__()
        self.delta = delta
        # Training starts at the analytical model, so delta must be exactly zero.
        # A zero output layer does that for an MLP and leaves its hidden layers random.
        output = delta.network[-1] if isinstance(delta, FeMLP) else delta
        for parameter in output.parameters():
            nn.init.zeros_(parameter)

    def forward(self, omega, context=None):
        if context is None or context.get("tau_e") is None:
            raise ValueError("a correction filter requires the subject's tau_e")
        return gamma_kernel(omega, 2, context["tau_e"]) * (1 + self.delta(omega, context))
