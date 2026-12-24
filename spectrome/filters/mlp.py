"""MLP for a complex excitatory filter."""

import torch
from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class FeMLP(nn.Module):
    """Map angular frequencies, and optionally the subject's tau_e, to filter values.

    Input:
        omega: [F] angular frequencies in radians per second.
        context: For a conditioned model, a mapping with ``tau_e`` in seconds: one
            scalar, or a column [S, 1] with one value per subject.

    Output:
        A complex tensor [F] with one filter value per frequency, or [S, F] when a
        conditioned model receives a column of tau_e values.
    """

    def __init__(self, hidden_sizes, omega_scale, activation="tanh",
                 tau_e_conditioned=False, harmonics=0):
        """Initialize the MLP.

        Args:
            hidden_sizes: Units in each hidden layer, e.g. (8,).
            omega_scale: Positive frequency divisor applied to omega.
            activation: Hidden activation, tanh (default) or sigmoid.
            tau_e_conditioned: Also condition on the subject's fixed tau_e (seconds).
            harmonics: Number of sine and cosine pairs to append to raw frequency.
        """
        super().__init__()
        if not hidden_sizes or any(type(size) is not int or size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integer widths")
        if not 0 < omega_scale < float("inf"):
            raise ValueError("omega_scale must be finite and positive (rad/s)")
        if activation not in ACTIVATIONS:
            raise ValueError("activation must be tanh or sigmoid")
        if type(harmonics) is not int or not 0 <= harmonics <= 8:
            raise ValueError("harmonics must be an integer from 0 to 8")
        self.harmonics = harmonics
        self.tau_e_conditioned = tau_e_conditioned
        self.register_buffer("omega_scale", torch.tensor(float(omega_scale), dtype=torch.float64))

        # The final linear layer outputs unrestricted real and imaginary parts.
        layers, width = [], 1 + 2 * harmonics + int(tau_e_conditioned)
        for next_width in hidden_sizes:
            layers.extend([nn.Linear(width, next_width), ACTIVATIONS[activation]()])
            width = next_width
        layers.append(nn.Linear(width, 2))
        self.network = nn.Sequential(*layers).double()

    def forward(self, omega, context=None):
        inputs = encode_frequency(omega / self.omega_scale, self.harmonics)  # [F, 1 + 2K]
        if self.tau_e_conditioned:
            tau_e = scaled_tau_e(context)  # scalar, or [S, 1]
            tau_e = tau_e.expand(*tau_e.shape[:-1], len(omega))  # [F] or [S, F]
            inputs = torch.cat((inputs.expand(*tau_e.shape, -1), tau_e.unsqueeze(-1)), dim=-1)
        components = self.network(inputs)
        return torch.complex(components[..., 0], components[..., 1])


def encode_frequency(x, harmonics):
    """Return x followed by sin(kπx), cos(kπx) for k = 1 to ``harmonics``."""
    raw = x.unsqueeze(-1)
    if harmonics == 0:
        return raw
    angles = raw * (torch.pi * torch.arange(1, harmonics + 1, dtype=x.dtype))
    encoded = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
    return torch.cat((raw, encoded), dim=-1)


def scaled_tau_e(context):
    """Return the subject's tau_e / 0.01 s; the cohort's values then lie near 1."""
    if context is None or context.get("tau_e") is None:
        raise ValueError("a tau_e_conditioned model requires the subject's tau_e")
    tau_e = torch.as_tensor(context["tau_e"], dtype=torch.float64)
    if not (torch.isfinite(tau_e) & (tau_e > 0)).all() or not (tau_e.numel() == 1 or tau_e.shape[1:] == (1,)):
        raise ValueError("tau_e must be finite and positive: one scalar, or a column [S, 1]")
    return tau_e / 0.01
