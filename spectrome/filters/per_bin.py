"""A free complex value for every bin of one frequency grid."""

import torch
from torch import nn


class PerBinFilter(nn.Module):
    """Filter values ``a_j + i*b_j`` for each frequency ``j`` of a fixed grid.

    ``omega_grid`` is the angular-frequency grid the values belong to and
    ``init_values`` the complex starting value at each bin. Both real and
    imaginary parts train. The values mean nothing on another grid, so
    ``forward`` refuses any ``omega`` that is not that grid. The filter reads
    no subject values.
    """

    context_keys = ()

    def __init__(self, omega_grid, init_values):
        super().__init__()
        grid = torch.as_tensor(omega_grid, dtype=torch.float64).detach().clone()
        values = torch.as_tensor(init_values, dtype=torch.complex128).detach()
        if grid.ndim != 1 or grid.numel() == 0 or not torch.isfinite(grid).all():
            raise ValueError("omega_grid must be a nonempty finite 1-D grid")
        if values.shape != grid.shape or not torch.isfinite(values).all():
            raise ValueError("init_values must hold one complex value per frequency")
        self.register_buffer("omega_grid", grid)
        self.real = nn.Parameter(values.real.clone())
        self.imag = nn.Parameter(values.imag.clone())

    def forward(self, omega, context=None):
        omega = torch.as_tensor(omega, dtype=self.omega_grid.dtype,
                                device=self.omega_grid.device)
        if (omega.shape != self.omega_grid.shape
                or not torch.allclose(omega, self.omega_grid, atol=1e-12, rtol=1e-12)):
            raise ValueError("PerBinFilter is fitted to one frequency grid; omega differs")
        return torch.complex(self.real, self.imag)
