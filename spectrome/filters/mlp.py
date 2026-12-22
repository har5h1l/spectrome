"""MLP for a complex excitatory filter."""

import torch
from torch import nn


def validate_harmonics(harmonics):
    if type(harmonics) is not int or not 0 <= harmonics <= 8:
        raise ValueError("harmonics must be an integer from 0 to 8")


def encode_frequency(x, harmonics):
    """Return x followed by sin(kπx), cos(kπx) for successive k."""
    validate_harmonics(harmonics)
    raw = x.unsqueeze(-1)
    if harmonics == 0:
        return raw
    indices = torch.arange(1, harmonics + 1, dtype=x.dtype, device=x.device)
    angles = raw * (torch.pi * indices)
    encoded = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
    return torch.cat((raw, encoded), dim=-1)


class FeMLP(nn.Module):
    """Map angular frequencies, and optionally subject tau_e, to filter values.

    Input:
        omega: [F] angular frequencies in radians per second.
        context: Includes a finite positive tau_e in seconds for conditioned models,
            one scalar or a column [S, 1] with one value per subject.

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
        validate_harmonics(harmonics)
        self.harmonics = harmonics
        hidden_sizes = tuple(hidden_sizes)
        self.hidden_sizes = hidden_sizes
        activations = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        if activation not in activations:
            raise ValueError("activation must be tanh or sigmoid")
        self.activation = activation
        if not isinstance(tau_e_conditioned, bool):
            raise ValueError("tau_e_conditioned must be a boolean")
        self.tau_e_conditioned = tau_e_conditioned
        self.context_keys = ("tau_e",) if tau_e_conditioned else ()

        if not hidden_sizes or any(type(size) is not int or size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integer widths")
        if not 0 < float(omega_scale) < float("inf"):
            raise ValueError("omega_scale must be finite and positive (rad/s)")

        self.register_buffer("omega_scale", torch.tensor(float(omega_scale), dtype=torch.float64))

        # The final linear layer outputs unrestricted real and imaginary parts.
        layers, width = [], 1 + 2 * harmonics + int(tau_e_conditioned)
        for next_width in hidden_sizes:
            layers.extend([nn.Linear(width, next_width), activations[activation]()])
            width = next_width
        layers.append(nn.Linear(width, 2))

        self.network = nn.Sequential(*layers).double()

    def forward(self, omega, context=None):
        omega = torch.as_tensor(omega, dtype=self.omega_scale.dtype,
                                device=self.omega_scale.device)
        normalized_omega = omega / self.omega_scale
        inputs = encode_frequency(normalized_omega, self.harmonics)
        if self.tau_e_conditioned:
            tau_e = None if context is None else context.get("tau_e")
            try:
                tau_e = torch.as_tensor(tau_e, dtype=normalized_omega.dtype,
                                        device=normalized_omega.device)
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError("tau_e_conditioned model requires a finite positive scalar tau_e") from error
            is_column = tau_e.ndim == 2 and tau_e.shape[1] == 1
            if (not (tau_e.numel() == 1 or is_column) or not torch.isfinite(tau_e).all()
                    or not (tau_e > 0).all()):
                raise ValueError("tau_e_conditioned model requires a finite positive scalar tau_e")
            tau_feature = (tau_e if is_column else tau_e.reshape(())) / 0.01
            tau_feature = tau_feature.expand(*tau_feature.shape[:-1], *normalized_omega.shape)
            inputs = torch.cat((inputs.expand(*tau_feature.shape, -1),
                                tau_feature.unsqueeze(-1)), dim=-1)
        components = self.network(inputs)
        return torch.complex(components[..., 0], components[..., 1])
