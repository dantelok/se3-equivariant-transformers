"""Real spherical harmonics Y_l^m for arbitrary degree l, pure PyTorch.

Provides both a functional API (``spherical_harmonics``) and an ``nn.Module``
wrapper (``SphericalHarmonics``) with no learnable parameters.

Conventions:
- Condon-Shortley phase: associated Legendre polynomials include the (-1)^m factor
- m-ordering: m runs from -l to +l (ascending): m = -l, -l+1, ..., 0, ..., l-1, l
- Output ordering: all harmonics concatenated by degree:
    [Y_0^0, Y_1^{-1}, Y_1^0, Y_1^1, Y_2^{-2}, Y_2^{-1}, Y_2^0, Y_2^1, Y_2^2, ...]
  giving a total of (l_max+1)^2 components.

Real spherical harmonics definition:
    Y_l^m = sqrt(2) * N_l^m * P_l^m(cos(theta)) * cos(m*phi)        for m > 0
    Y_l^0 = N_l^0 * P_l^0(cos(theta))                                for m = 0
    Y_l^m = sqrt(2) * N_l^{|m|} * P_l^{|m|}(cos(theta)) * sin(|m|*phi)  for m < 0

where N_l^m = sqrt((2l+1)/(4*pi) * (l-m)!/(l+m)!).

All operations are differentiable through PyTorch autograd.
"""

from __future__ import annotations

import math

import torch.nn as nn
from typing import Dict, Tuple

import torch
from torch import Tensor


# ============================================================================
# Associated Legendre Polynomials
# ============================================================================


def associated_legendre(l_max: int, x: Tensor) -> Dict[Tuple[int, int], Tensor]:
    """Compute associated Legendre polynomials P_l^m(x) with Condon-Shortley phase.

    Uses the stable three-term recurrence:
        P_m^m(x) = (-1)^m * (2m-1)!! * (1-x^2)^{m/2}
        P_{m+1}^m(x) = x * (2m+1) * P_m^m(x)
        P_{l+1}^m(x) = ((2l+1)*x*P_l^m(x) - (l+m)*P_{l-1}^m(x)) / (l-m+1)

    Args:
        l_max: Maximum degree l.
        x: Tensor of shape (...) with values in [-1, 1] (typically cos(theta)).

    Returns:
        Dictionary mapping (l, m) to P_l^m(x), each with shape matching x.
        Only non-negative m are returned (m = 0, 1, ..., l for each l).
    """
    x = x.to(torch.float64)
    P: Dict[Tuple[int, int], Tensor] = {}

    # sin_theta = sqrt(1 - x^2), clamped for numerical stability
    sin_theta = torch.sqrt((1.0 - x * x).clamp(min=0.0))

    # Seed: P_0^0 = 1
    P[(0, 0)] = torch.ones_like(x)

    for m in range(1, l_max + 1):
        # Sectoral recurrence: P_m^m = (-1)^m * (2m-1)!! * sin_theta^m
        # Equivalently: P_m^m = -(2m-1) * sin_theta * P_{m-1}^{m-1}
        # The negative sign is the Condon-Shortley phase applied incrementally.
        P[(m, m)] = -(2 * m - 1) * sin_theta * P[(m - 1, m - 1)]

    for m in range(0, l_max):
        # One-step recurrence: P_{m+1}^m = x * (2m+1) * P_m^m
        if m + 1 <= l_max:
            P[(m + 1, m)] = x * (2 * m + 1) * P[(m, m)]

    for m in range(0, l_max + 1):
        for l in range(m + 1, l_max):
            # General recurrence: raise l by 1
            # P_{l+1}^m = ((2l+1)*x*P_l^m - (l+m)*P_{l-1}^m) / (l-m+1)
            l_cur = l
            P[(l_cur + 1, m)] = (
                (2 * l_cur + 1) * x * P[(l_cur, m)] - (l_cur + m) * P[(l_cur - 1, m)]
            ) / (l_cur - m + 1)

    return P


# ============================================================================
# Normalization Coefficients
# ============================================================================


def _normalization(l: int, m: int) -> float:
    """Compute the normalization factor N_l^m for real spherical harmonics.

    N_l^m = sqrt((2l+1)/(4*pi) * (l-m)!/(l+m)!)

    Args:
        l: Degree (non-negative integer).
        m: Absolute value of order (0 <= m <= l).

    Returns:
        Normalization coefficient as a float.
    """
    return math.sqrt(
        (2 * l + 1) / (4.0 * math.pi) * math.factorial(l - m) / math.factorial(l + m)
    )


# ============================================================================
# Spherical Harmonics
# ============================================================================


def spherical_harmonics(l_max: int, directions: Tensor) -> Tensor:
    """Evaluate real spherical harmonics Y_l^m up to degree l_max.

    Args:
        l_max: Maximum degree l (non-negative integer).
        directions: Unit vectors (x, y, z) of shape (batch, 3).

    Returns:
        Tensor of shape (batch, (l_max+1)^2) with harmonics concatenated by degree:
        [Y_0^0, Y_1^{-1}, Y_1^0, Y_1^1, Y_2^{-2}, ..., Y_{l_max}^{l_max}].
    """
    directions = directions.to(torch.float64)
    x_cart = directions[:, 0]
    y_cart = directions[:, 1]
    z_cart = directions[:, 2]

    # Convert Cartesian (x, y, z) -> spherical (theta, phi)
    # theta = polar angle from +z axis, phi = azimuthal angle in xy-plane
    cos_theta = z_cart  # assumes unit vectors
    phi = torch.atan2(y_cart, x_cart)

    # Compute associated Legendre polynomials
    P = associated_legendre(l_max, cos_theta)

    sqrt2 = math.sqrt(2.0)
    n_components = (l_max + 1) ** 2
    batch = directions.shape[0]
    Y = torch.zeros(batch, n_components, dtype=torch.float64, device=directions.device)

    idx = 0
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            abs_m = abs(m)
            N_lm = _normalization(l, abs_m)
            P_lm = P[(l, abs_m)]

            if m > 0:
                Y[:, idx] = sqrt2 * N_lm * P_lm * torch.cos(m * phi)
            elif m == 0:
                Y[:, idx] = N_lm * P_lm
            else:  # m < 0
                Y[:, idx] = sqrt2 * N_lm * P_lm * torch.sin(abs_m * phi)

            idx += 1

    return Y


# ============================================================================
# nn.Module wrapper
# ============================================================================


class SphericalHarmonics(nn.Module):
    """nn.Module wrapper for real spherical harmonic evaluation.

    No learnable parameters. Stores ``l_max`` as a fixed attribute.

    Args:
        l_max: Maximum degree l (non-negative integer).
    """

    def __init__(self, l_max: int):
        super().__init__()
        self.l_max = l_max

    def forward(self, directions: Tensor) -> Tensor:
        """Evaluate real spherical harmonics at given unit directions.

        Args:
            directions: Unit vectors of shape (batch, 3).

        Returns:
            Tensor of shape (batch, (l_max+1)^2).
        """
        return spherical_harmonics(self.l_max, directions)

    def extra_repr(self) -> str:
        return f"l_max={self.l_max}"
