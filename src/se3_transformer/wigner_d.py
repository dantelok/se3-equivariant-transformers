"""
Wigner D-matrices D^(l)(R) for arbitrary degree l — pure PyTorch, no e3nn.

Conventions:
- Condon-Shortley phase convention
- m-ordering: -l to +l (ascending)
- Real spherical harmonic basis (not complex)

Approach: Euler-angle decomposition via ZYZ convention.
  D^(l)_{m'm}(alpha, beta, gamma) = exp(-i*m'*alpha) * d^(l)_{m'm}(beta) * exp(-i*m*gamma)
then convert to real SH basis: D_real = U @ D_complex @ U^dagger.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import List

import torch
from torch import Tensor

# ============================================================================
# Euler angle extraction (high-precision for float64)
# ============================================================================


def _matrix_to_euler_precise(R: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Convert rotation matrices to ZYZ Euler angles with precision suitable
    for Wigner D-matrix computation.

    Uses a tighter clamp than utils.matrix_to_euler so that float64 rotations
    near the identity (or near 180-degree flips) produce accurate angles.

    Args:
        R: Rotation matrices of shape (..., 3, 3)

    Returns:
        (alpha, beta, gamma) each of shape (...)
    """
    # Clamp R[2,2] to exactly [-1, 1] for acos safety
    cos_beta = R[..., 2, 2].clamp(-1.0, 1.0)
    beta = torch.acos(cos_beta)

    safe_sb = torch.sin(beta).clamp(min=1e-10)

    alpha = torch.atan2(R[..., 1, 2] / safe_sb, R[..., 0, 2] / safe_sb)
    gamma = torch.atan2(R[..., 2, 1] / safe_sb, -R[..., 2, 0] / safe_sb)

    # Gimbal lock: |cos(beta)| ~ 1 (beta ~ 0 or beta ~ pi)
    gimbal = cos_beta.abs() > 1.0 - 1e-6
    if gimbal.any():
        # beta ~ 0: R ≈ Rz(alpha+gamma), so alpha+gamma = atan2(R10, R00)
        # beta ~ pi: R ≈ Rz(alpha-gamma) @ diag(1,-1,-1)... alpha-gamma = atan2(-R10, -R00)
        gimbal_zero = gimbal & (cos_beta > 0)  # beta ~ 0
        gimbal_pi = gimbal & (cos_beta < 0)    # beta ~ pi

        apg = torch.atan2(R[..., 1, 0], R[..., 0, 0])   # alpha + gamma
        amg = torch.atan2(-R[..., 1, 0], -R[..., 0, 0])  # alpha - gamma

        alpha = torch.where(gimbal_zero, apg, alpha)
        alpha = torch.where(gimbal_pi, amg, alpha)
        gamma = torch.where(gimbal, torch.zeros_like(gamma), gamma)

    return alpha, beta, gamma


# ============================================================================
# Complex-to-real spherical harmonic basis
# ============================================================================

_BASIS_CACHE: dict[int, Tensor] = {}


def _complex_to_real_basis(l: int) -> Tensor:
    """Return the unitary matrix U of shape (2l+1, 2l+1) that transforms
    from complex to real spherical harmonic basis.

    This is the conjugate transpose of the real-to-complex change of basis Q:
        U = Q†

    The real-to-complex matrix Q follows the e3nn convention, which includes
    a global phase factor (-1j)^l that ensures Clebsch-Gordan coefficients
    are real in the real basis.

    Rows are indexed by real-basis m_real = -l,...,+l.
    Columns are indexed by complex-basis m_complex = -l,...,+l.
    """
    if l in _BASIS_CACHE:
        return _BASIS_CACHE[l]

    dim = 2 * l + 1

    # Build Q (real -> complex), following e3nn convention
    Q = torch.zeros(dim, dim, dtype=torch.complex128)
    for m in range(-l, 0):
        Q[l + m, l + abs(m)] = 1.0 / math.sqrt(2)
        Q[l + m, l - abs(m)] = -1j / math.sqrt(2)
    Q[l, l] = 1.0
    for m in range(1, l + 1):
        Q[l + m, l + abs(m)] = (-1) ** m / math.sqrt(2)
        Q[l + m, l - abs(m)] = 1j * (-1) ** m / math.sqrt(2)

    # Critical: global phase factor that makes CG coefficients real
    Q = (-1j) ** l * Q

    # U = Q† (complex -> real)
    U = Q.conj().T

    _BASIS_CACHE[l] = U
    return U


# ============================================================================
# Wigner small-d matrix (complex basis)
# ============================================================================


@lru_cache(maxsize=64)
def _factorial_table(n: int) -> List[float]:
    """Precompute factorials 0! through n!."""
    table = [1.0] * (n + 1)
    for i in range(1, n + 1):
        table[i] = table[i - 1] * i
    return table


def small_d_matrix(l: int, beta: Tensor) -> Tensor:
    """Compute the Wigner small-d matrix d^(l)(beta) in the COMPLEX basis.

    Uses the explicit sum formula:
      d^(l)_{m'm}(beta) = sum_s [(-1)^s * sqrt(fact(l+m')*fact(l-m')*fact(l+m)*fact(l-m))
                           / (fact(l+m'-s)*fact(l-m-s)*fact(s)*fact(s-m'+m))
                           * cos(beta/2)^(2l+m'-m-2s) * sin(beta/2)^(2s-m'+m)]

    Args:
        l: Non-negative integer degree.
        beta: Tensor of shape (...) — the polar Euler angle.

    Returns:
        Complex tensor of shape (..., 2l+1, 2l+1).
    """
    if l == 0:
        return torch.ones(*beta.shape, 1, 1, dtype=torch.complex128, device=beta.device)

    dim = 2 * l + 1
    fact = _factorial_table(2 * l)

    # Precompute cos(beta/2) and sin(beta/2)
    half_beta = beta / 2.0
    cb = torch.cos(half_beta)  # (...)
    sb = torch.sin(half_beta)  # (...)

    # Build the matrix entry-by-entry using the explicit formula.
    # Precompute all needed powers of cb and sb to avoid repeated pow calls.
    max_power = 2 * l
    # cb_pows[k] = cb^k, sb_pows[k] = sb^k for k = 0..2l
    cb_pows = [torch.ones_like(beta)]
    sb_pows = [torch.ones_like(beta)]
    for k in range(1, max_power + 1):
        cb_pows.append(cb_pows[-1] * cb)
        sb_pows.append(sb_pows[-1] * sb)

    d_entries = []
    for mp in range(-l, l + 1):
        row = []
        for m in range(-l, l + 1):
            # Sum over valid s values where all factorials are non-negative:
            #   l+mp-s >= 0, l-m-s >= 0, s >= 0, s-mp+m >= 0
            s_min = max(0, mp - m)
            s_max = min(l + mp, l - m)

            prefactor_common = math.sqrt(
                fact[l + mp] * fact[l - mp] * fact[l + m] * fact[l - m]
            )

            val = torch.zeros_like(beta)
            for s in range(s_min, s_max + 1):
                denom = fact[l + mp - s] * fact[l - m - s] * fact[s] * fact[s - mp + m]
                coeff = ((-1) ** s) * prefactor_common / denom

                p_cb = 2 * l + mp - m - 2 * s
                p_sb = 2 * s - mp + m

                val = val + coeff * cb_pows[p_cb] * sb_pows[p_sb]

            row.append(val)
        d_entries.append(row)

    # Stack into (..., dim, dim) tensor
    d = torch.stack([torch.stack(row, dim=-1) for row in d_entries], dim=-2)
    return d.to(dtype=torch.complex128)


# ============================================================================
# Wigner D-matrix (real spherical harmonic basis)
# ============================================================================


def wigner_d_matrix(l: int, R: Tensor) -> Tensor:
    """Compute D^(l)(R) in the REAL spherical harmonic basis.

    D is a **homomorphism**: D(R1) @ D(R2) = D(R1 @ R2).
    D is **orthogonal**: D(R)^T @ D(R) = I.

    Feature rotation convention: steerable features transform as f -> D(R) @ f.
    CG equivariance: TP(D(R)f1, D(R)f2) = D(R) TP(f1, f2).

    Args:
        l: Non-negative integer degree.
        R: Rotation matrices of shape (..., 3, 3).

    Returns:
        Real tensor of shape (..., 2l+1, 2l+1).
    """
    if l == 0:
        return torch.ones(*R.shape[:-2], 1, 1, dtype=R.dtype, device=R.device)

    # 1. Extract Euler angles
    alpha, beta, gamma = _matrix_to_euler_precise(R)

    # 2. Compute small-d matrix in complex basis
    d = small_d_matrix(l, beta.to(dtype=torch.float64))

    # 3. Build full complex D-matrix
    dim = 2 * l + 1
    m_values = torch.arange(-l, l + 1, dtype=torch.float64, device=R.device)

    alpha_64 = alpha.to(dtype=torch.float64)
    gamma_64 = gamma.to(dtype=torch.float64)

    phase_alpha = torch.exp(-1j * m_values.unsqueeze(0) * alpha_64.unsqueeze(-1))
    phase_alpha = phase_alpha.unsqueeze(-1)

    phase_gamma = torch.exp(-1j * m_values.unsqueeze(0) * gamma_64.unsqueeze(-1))
    phase_gamma = phase_gamma.unsqueeze(-2)

    D_complex = phase_alpha * d * phase_gamma

    # 4. Convert to real basis
    U = _complex_to_real_basis(l).to(device=R.device)
    D_real = U @ D_complex @ U.conj().T

    D_real = D_real.real.to(dtype=R.dtype)
    return D_real


def wigner_d_matrices(l_max: int, R: Tensor) -> List[Tensor]:
    """Compute all D^(l) for l = 0, ..., l_max.

    Args:
        l_max: Maximum degree.
        R: Rotation matrices of shape (..., 3, 3).

    Returns:
        List of real tensors [D^(0), D^(1), ..., D^(l_max)],
        where D^(l) has shape (..., 2l+1, 2l+1).
    """
    return [wigner_d_matrix(l, R) for l in range(l_max + 1)]


# ============================================================================
# nn.Module wrapper
# ============================================================================


class WignerD(torch.nn.Module):
    """nn.Module wrapper for Wigner D-matrix computation.

    No learnable parameters. Stores ``l_max`` as a fixed attribute.

    Args:
        l_max: Maximum degree l (non-negative integer).
    """

    def __init__(self, l_max: int):
        super().__init__()
        self.l_max = l_max

    def forward(self, R: Tensor) -> List[Tensor]:
        """Compute all D^(l) for l = 0, ..., l_max.

        Args:
            R: Rotation matrices of shape (..., 3, 3).

        Returns:
            List of real tensors [D^(0), D^(1), ..., D^(l_max)].
        """
        return wigner_d_matrices(self.l_max, R)

    def extra_repr(self) -> str:
        return f"l_max={self.l_max}"
