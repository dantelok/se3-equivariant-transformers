"""Clebsch-Gordan coefficients for SO(3), pure PyTorch.

Conventions:
- Condon-Shortley phase convention (consistent with spherical_harmonics.py)
- m-ordering: m runs from -l to +l (ascending)
- Computed in float64 for numerical precision

Algorithm: Recursive ladder operator method.
1. Start from highest weight state: C^{l1,l1; l2,l2}_{l1+l2, l1+l2} = 1
2. Apply lowering operator J_- to generate all CG coefficients for l = l1+l2
3. Use orthogonality to find starting coefficient for l = l1+l2-1
4. Repeat lowering for each l down to |l1-l2|

All tensors are PyTorch tensors computed in float64. Results are cached.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import Tensor


# Module-level cache for CG coefficient tensors
_cg_cache: Dict[Tuple[int, int, int], Tensor] = {}


# ============================================================================
# Helper: ladder operator coefficients
# ============================================================================


def _lowering_coeff(l: int, m: int) -> float:
    """Coefficient for J_- |l, m> = sqrt((l+m)(l-m+1)) |l, m-1>.

    Returns sqrt((l+m)(l-m+1)).
    """
    return math.sqrt((l + m) * (l - m + 1))


# ============================================================================
# Clebsch-Gordan Coefficients
# ============================================================================


def clebsch_gordan(l1: int, l2: int, l: int) -> Tensor:
    """Compute the Clebsch-Gordan coefficient tensor C^{l1, l2}_{l}.

    Uses the recursive ladder operator method with Condon-Shortley phase.

    Args:
        l1: First angular momentum quantum number (non-negative integer).
        l2: Second angular momentum quantum number (non-negative integer).
        l: Total angular momentum quantum number (non-negative integer).

    Returns:
        Tensor of shape (2*l1+1, 2*l2+1, 2*l+1) with dtype float64.
        Entry C[m1+l1, m2+l2, m+l] = <l1,m1; l2,m2 | l,m>.
        Returns zeros if l is outside the valid range |l1-l2| to l1+l2.
    """
    key = (l1, l2, l)
    if key in _cg_cache:
        return _cg_cache[key]

    dim1 = 2 * l1 + 1
    dim2 = 2 * l2 + 1
    dim = 2 * l + 1
    C = torch.zeros(dim1, dim2, dim, dtype=torch.float64)

    # Triangle inequality check
    if l < abs(l1 - l2) or l > l1 + l2:
        _cg_cache[key] = C
        return C

    # We compute CG coefficients for all valid l values from l1+l2 down to
    # |l1-l2| together, then extract the one we need. This is because the
    # orthogonality step requires knowing the coefficients for higher l values.
    # We store them all in a dict indexed by l_val.
    l_min = abs(l1 - l2)
    l_max = l1 + l2

    all_cg: Dict[int, torch.Tensor] = {}

    for l_val in range(l_max, l_min - 1, -1):
        cg = torch.zeros(dim1, dim2, 2 * l_val + 1, dtype=torch.float64)

        if l_val == l_max:
            # Highest weight state: C^{l1,l1; l2,l2}_{l_max, l_max} = 1
            # m1 = l1, m2 = l2, m = l_max = l1 + l2
            cg[l1 + l1, l2 + l2, l_val + l_val] = 1.0
        else:
            # Find starting coefficient using orthogonality with all higher l values.
            # For the state |l_val, l_val>, we need m1 + m2 = l_val.
            # The starting vector must be orthogonal to the m = l_val states of
            # all higher l values.

            # Collect the m = l_val column vectors from higher l values
            # Each is a vector of length dim1 * dim2 (flattened over m1, m2 pairs
            # with m1 + m2 = l_val).
            m = l_val  # target total m

            # Enumerate valid (m1, m2) pairs with m1+m2 = m
            pairs = []
            for m1 in range(-l1, l1 + 1):
                m2 = m - m1
                if -l2 <= m2 <= l2:
                    pairs.append((m1, m2))

            n_pairs = len(pairs)
            if n_pairs == 0:
                all_cg[l_val] = cg
                continue

            # Build matrix of higher-l coefficients at m = l_val
            higher_vecs = []
            for l_higher in range(l_max, l_val, -1):
                if l_higher in all_cg:
                    vec = torch.zeros(n_pairs, dtype=torch.float64)
                    cg_higher = all_cg[l_higher]
                    for i, (m1, m2) in enumerate(pairs):
                        if l_val <= l_higher:
                            vec[i] = cg_higher[m1 + l1, m2 + l2, l_val + l_higher]
                    higher_vecs.append(vec)

            if len(higher_vecs) == 0:
                # No higher l values computed yet (shouldn't happen for l_val < l_max)
                # Just set the first valid pair
                m1, m2 = pairs[0]
                cg[m1 + l1, m2 + l2, l_val + l_val] = 1.0
            else:
                # Find null space: vector orthogonal to all higher_vecs
                H = torch.stack(higher_vecs, dim=0)  # (n_higher, n_pairs)

                # Use SVD to find null space
                _, S, Vt = torch.linalg.svd(H, full_matrices=True)
                # The null space is spanned by the last rows of Vt
                # (those with singular values = 0 or beyond the rank)
                rank = (S > 1e-10).sum().item()
                null_vec = Vt[rank]  # first null space vector

                # Normalize
                norm = torch.norm(null_vec)
                if norm > 1e-15:
                    null_vec = null_vec / norm

                # Convention: choose sign so that the coefficient for the
                # pair with largest |m1| (i.e., m1 = l1 or closest) is positive,
                # matching the Condon-Shortley convention.
                # Standard convention: C^{l1, l_val-l1; l2, l2-(l_val-l1)}_{l_val, l_val}
                # should satisfy a specific sign. We use the convention that
                # <l1, l1; l2, l_val-l1 | l_val, l_val> >= 0.
                # Find the index for m1 = l1
                sign_idx = None
                for i, (m1, m2) in enumerate(pairs):
                    if m1 == l1:
                        sign_idx = i
                        break
                if sign_idx is not None and abs(null_vec[sign_idx]) > 1e-15:
                    if null_vec[sign_idx] < 0:
                        null_vec = -null_vec
                else:
                    # Fallback: first nonzero element positive
                    for i in range(n_pairs):
                        if abs(null_vec[i]) > 1e-15:
                            if null_vec[i] < 0:
                                null_vec = -null_vec
                            break

                # Set the starting coefficients
                for i, (m1, m2) in enumerate(pairs):
                    cg[m1 + l1, m2 + l2, l_val + l_val] = null_vec[i]

        # Apply lowering operator to fill in all m values from l_val down to -l_val
        for m in range(l_val, -l_val, -1):
            # Target: m - 1
            # J_- |l_val, m> = sqrt((l_val+m)(l_val-m+1)) |l_val, m-1>
            lhs_coeff = _lowering_coeff(l_val, m)
            if abs(lhs_coeff) < 1e-15:
                continue

            for m1 in range(-l1, l1 + 1):
                m2 = m - m1
                if m2 < -l2 or m2 > l2:
                    continue

                # From the relation:
                # lhs_coeff * C^{l1,m1; l2,m2}_{l_val, m-1} =
                #   sqrt((l1+m1)(l1-m1+1)) * C^{l1,m1-1; l2,m2}_{l_val, m} +
                #   sqrt((l2+m2)(l2-m2+1)) * C^{l1,m1; l2,m2-1}_{l_val, m}

                # But we need to be careful: we iterate over (m1, m2) for the
                # SOURCE state |l_val, m>, and compute the TARGET state |l_val, m-1>.
                # The lowering acts on the coupled state, which translates to
                # lowering on each uncoupled factor.

                # For target m-1: need m1' + m2' = m - 1
                # Contribution from J_-^(1): m1' = m1-1, m2' = m2
                if m1 - 1 >= -l1:
                    contrib1 = _lowering_coeff(l1, m1) * cg[m1 + l1, m2 + l2, m + l_val]
                    cg[m1 - 1 + l1, m2 + l2, m - 1 + l_val] += contrib1 / lhs_coeff

                # Contribution from J_-^(2): m1' = m1, m2' = m2-1
                if m2 - 1 >= -l2:
                    contrib2 = _lowering_coeff(l2, m2) * cg[m1 + l1, m2 + l2, m + l_val]
                    cg[m1 + l1, m2 - 1 + l2, m - 1 + l_val] += contrib2 / lhs_coeff

        # Normalize each m column (should already be normalized, but enforce)
        for m in range(-l_val, l_val + 1):
            col = cg[:, :, m + l_val]
            norm = torch.norm(col)
            if norm > 1e-15:
                cg[:, :, m + l_val] = col / norm

        all_cg[l_val] = cg

    # Extract the complex-basis CG, then transform to real SH basis.
    # C_real[i,j,k] = sum_{a,b,c} conj(U1[i,a]) conj(U2[j,b]) Ul[k,c] C_complex[a,b,c]
    # With the e3nn-convention U (including the (-1j)^l phase factor),
    # this transform produces purely real results.
    result_complex = all_cg.get(l, C)

    from se3_transformer.wigner_d import _complex_to_real_basis
    U1 = _complex_to_real_basis(l1)
    U2 = _complex_to_real_basis(l2)
    Ul = _complex_to_real_basis(l)
    result = torch.einsum(
        "ia,jb,kc,abc->ijk",
        U1.conj(), U2.conj(), Ul, result_complex.to(torch.complex128),
    ).real

    _cg_cache[key] = result
    return result


# ============================================================================
# CG Change-of-Basis Matrix
# ============================================================================


def cg_matrix(l1: int, l2: int) -> Tensor:
    """Full change-of-basis matrix from tensor product to direct sum.

    Maps the tensor product space V_{l1} x V_{l2} (dimension (2l1+1)(2l2+1))
    to the direct sum V_{|l1-l2|} + ... + V_{l1+l2}.

    The matrix is orthogonal (unitary change of basis).

    Args:
        l1: First angular momentum quantum number.
        l2: Second angular momentum quantum number.

    Returns:
        Tensor of shape ((2*l1+1)*(2*l2+1), sum_{l} (2*l+1)) with dtype float64.
        The matrix is orthogonal: C^T @ C = I and C @ C^T = I.
    """
    dim_prod = (2 * l1 + 1) * (2 * l2 + 1)
    l_min = abs(l1 - l2)
    l_max = l1 + l2
    dim_sum = sum(2 * l + 1 for l in range(l_min, l_max + 1))

    # dim_prod should equal dim_sum (completeness)
    assert dim_prod == dim_sum, f"Dimension mismatch: {dim_prod} != {dim_sum}"

    Q = torch.zeros(dim_prod, dim_sum, dtype=torch.float64)

    col_offset = 0
    for l in range(l_min, l_max + 1):
        cg = clebsch_gordan(l1, l2, l)  # (2l1+1, 2l2+1, 2l+1)
        for m_idx in range(2 * l + 1):
            col = col_offset + m_idx
            for m1_idx in range(2 * l1 + 1):
                for m2_idx in range(2 * l2 + 1):
                    row = m1_idx * (2 * l2 + 1) + m2_idx
                    Q[row, col] = cg[m1_idx, m2_idx, m_idx]
        col_offset += 2 * l + 1

    return Q


# ============================================================================
# Cache Management
# ============================================================================


def clear_cg_cache() -> None:
    """Clear the cached CG coefficients."""
    _cg_cache.clear()
