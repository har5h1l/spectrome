"""A free complex value for every bin of one frequency grid."""

import torch
from torch import nn


class PerBinFilter(nn.Module):
    """Filter values ``a_j + i*b_j`` for each frequency ``j`` of a fixed grid.

    ``omega_grid`` is the angular-frequency grid the values belong to and
    ``init_values`` the complex starting value at each bin. The values mean
    nothing on another grid, so ``forward`` refuses any ``omega`` that is not
    that grid.
    """

    def __init__(self, omega_grid, init_values):
        super().__init__()
        if init_values.shape != omega_grid.shape:
            raise ValueError("init_values must hold one complex value per frequency")
        self.register_buffer("omega_grid", omega_grid.detach().clone())
        self.real = nn.Parameter(init_values.real.clone())
        self.imag = nn.Parameter(init_values.imag.clone())

    def forward(self, omega, context=None):
        if (omega.shape != self.omega_grid.shape
                or not torch.allclose(omega, self.omega_grid, atol=1e-12, rtol=1e-12)):
            raise ValueError("PerBinFilter is fitted to one frequency grid; omega differs")
        return torch.complex(self.real, self.imag)
