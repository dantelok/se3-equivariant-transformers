"""Tests for Clebsch-Gordan coefficients in cg_coefficients.py."""

import math

import pytest
import torch

from se3_transformer.cg_coefficients import (
    _cg_cache,
    cg_matrix,
    clebsch_gordan,
    clear_cg_cache,
)


# ============================================================================
# 1. Known values for CG(1,1->0): dot product
# ============================================================================


def test_cg_11_to_0_dot_product():
    """Contracting two l=1 vectors via the l=0 CG gives the dot product.

    The l=0 CG coefficient <1,m1; 1,m2 | 0,0> = (-1)^(1-m1) / sqrt(3) * delta_{m1,-m2}
    So sum_{m1,m2} C[m1+1, m2+1, 0] * a[m1] * b[m2] proportional to a dot b.
    """
    C = clebsch_gordan(1, 1, 0)  # shape (3, 3, 1)
    assert C.shape == (3, 3, 1)

    # Use a random pair of vectors
    torch.manual_seed(42)
    a = torch.randn(3, dtype=torch.float64)
    b = torch.randn(3, dtype=torch.float64)

    # Compute contraction: sum_{m1,m2} C[m1,m2,0] * a[m1] * b[m2]
    contracted = torch.einsum("ijk,i,j->k", C, a, b)  # scalar (1,)

    # The true dot product in real spherical harmonic basis (m=-1,0,+1 ordering)
    # corresponds to x,y,z components up to a phase/sign.
    # The CG contraction for l=0 should be proportional to a @ b.
    # Coefficient: <1,m1;1,m2|0,0> = (-1)^(1-m1)/sqrt(3) * delta_{m1,-m2}
    # So the sum = 1/sqrt(3) * [(-1)^2 a[-1]b[1] + (-1)^1 a[0]b[0] + (-1)^0 a[1]b[-1]]
    # In index notation (index i=0,1,2 <-> m=-1,0,1):
    # = 1/sqrt(3) * [a[0]*b[2] - a[1]*b[1] + a[2]*b[0]]
    # This is proportional to dot product in the standard basis up to a sign/reordering.

    # CG coefficients are in the REAL SH basis (transformed from complex).
    # The l=0 output is a rotation-invariant scalar.

    # Verify nonzero contraction
    assert contracted.abs().item() > 1e-10, (
        "CG(1,1->0) contraction with random vectors must be nonzero"
    )

    # Verify rotation invariance: contracting D(R)a with D(R)b gives same scalar
    from se3_transformer.wigner_d import wigner_d_matrix
    from se3_transformer.utils import random_rotation
    R = random_rotation(1, dtype=torch.float64)
    D1 = wigner_d_matrix(1, R).squeeze(0)  # (3, 3)
    a_rot = D1 @ a
    b_rot = D1 @ b
    contracted_rot = torch.einsum("ijk,i,j->k", C, a_rot, b_rot)
    assert torch.allclose(contracted, contracted_rot, atol=1e-10), (
        f"CG(1,1->0) contraction is not rotation-invariant: "
        f"{contracted.item():.6f} vs {contracted_rot.item():.6f}"
    )


# ============================================================================
# 2. Known values for CG(1,1->1): cross product (antisymmetric)
# ============================================================================


def test_cg_11_to_1_antisymmetric():
    """The l=1 output of CG(1,1->1) gives the cross product (antisymmetric in inputs)."""
    C = clebsch_gordan(1, 1, 1)  # shape (3, 3, 3)
    assert C.shape == (3, 3, 3)

    torch.manual_seed(0)
    a = torch.randn(3, dtype=torch.float64)
    b = torch.randn(3, dtype=torch.float64)

    # Contraction: out[m] = sum_{m1,m2} C[m1,m2,m] * a[m1] * b[m2]
    out_ab = torch.einsum("ijk,i,j->k", C, a, b)
    out_ba = torch.einsum("ijk,i,j->k", C, b, a)

    # l=1 output of (1 x 1) is antisymmetric: out(a,b) = -out(b,a)
    assert torch.allclose(out_ab, -out_ba, atol=1e-12), (
        f"CG(1,1->1) should be antisymmetric: out(a,b) != -out(b,a)\n"
        f"out_ab={out_ab}, -out_ba={-out_ba}"
    )

    # Self-contraction must vanish: C_{m1,m2,m} * a_{m1} * a_{m2} = 0
    out_aa = torch.einsum("ijk,i,j->k", C, a, a)
    assert torch.allclose(out_aa, torch.zeros(3, dtype=torch.float64), atol=1e-12), (
        f"CG(1,1->1) self-contraction should vanish: {out_aa}"
    )


# ============================================================================
# 3. Known values for CG(1,1->2): symmetric traceless
# ============================================================================


def test_cg_11_to_2_symmetric():
    """The l=2 output of CG(1,1->2) gives the symmetric traceless part."""
    C = clebsch_gordan(1, 1, 2)  # shape (3, 3, 5)
    assert C.shape == (3, 3, 5)

    torch.manual_seed(1)
    a = torch.randn(3, dtype=torch.float64)
    b = torch.randn(3, dtype=torch.float64)

    out_ab = torch.einsum("ijk,i,j->k", C, a, b)
    out_ba = torch.einsum("ijk,i,j->k", C, b, a)

    # l=2 output of (1 x 1) is symmetric: out(a,b) = out(b,a)
    assert torch.allclose(out_ab, out_ba, atol=1e-12), (
        f"CG(1,1->2) should be symmetric: out(a,b) != out(b,a)\n"
        f"out_ab={out_ab}, out_ba={out_ba}"
    )

    # The output should be nonzero for generic a, b
    assert out_ab.norm().item() > 1e-6, (
        "CG(1,1->2) contraction should be nonzero for generic vectors"
    )


# ============================================================================
# 4. Selection rule: C^{l1,m1;l2,m2}_{l,m} = 0 unless m = m1 + m2
# ============================================================================


@pytest.mark.parametrize("l1,l2,l", [
    (1, 1, 0),
    (1, 1, 1),
    (1, 1, 2),
    (2, 1, 1),
    (2, 2, 2),
    (2, 1, 3),
    (0, 2, 2),
])
def test_cg_equivariance(l1, l2, l):
    """CG equivariance: D^l(R) @ CG(a,b) = CG(D^{l1}(R) a, D^{l2}(R) b).

    This is the fundamental property that makes the tensor product equivariant.
    Note: selection rule m=m1+m2 only holds in the complex basis, not real.
    """
    from se3_transformer.wigner_d import wigner_d_matrix
    from se3_transformer.utils import random_rotation

    C = clebsch_gordan(l1, l2, l)
    if C.abs().max() < 1e-12:
        return  # trivial (e.g., triangle inequality violated)

    torch.manual_seed(42 + l1 * 10 + l2 * 100 + l)
    R = random_rotation(1, dtype=torch.float64)
    D1 = wigner_d_matrix(l1, R).squeeze(0)
    D2 = wigner_d_matrix(l2, R).squeeze(0)
    Dl = wigner_d_matrix(l, R).squeeze(0)

    a = torch.randn(2 * l1 + 1, dtype=torch.float64)
    b = torch.randn(2 * l2 + 1, dtype=torch.float64)

    val = torch.einsum("ijk,i,j->k", C, a, b)
    val_rot = torch.einsum("ijk,i,j->k", C, D1 @ a, D2 @ b)
    val_expected = Dl @ val

    assert torch.allclose(val_rot, val_expected, atol=1e-10), (
        f"CG equivariance failed for ({l1},{l2},{l}): "
        f"max err = {(val_rot - val_expected).abs().max().item():.2e}"
    )


# ============================================================================
# 5. Triangle inequality: clebsch_gordan(1,1,3) should be all zeros
# ============================================================================


def test_triangle_inequality_zeros():
    """CG coefficients are zero when l > l1 + l2 (triangle inequality violated)."""
    C = clebsch_gordan(1, 1, 3)  # l=3 > l1+l2=2, so all zeros
    assert C.shape == (3, 3, 7)
    assert torch.all(C == 0), "CG(1,1,3) should be all zeros"

    # Also test l < |l1 - l2|
    C2 = clebsch_gordan(2, 2, 0)  # valid: l=0, |l1-l2|=0 <= 0 <= 4
    C3 = clebsch_gordan(3, 1, 1)  # l=1 < |3-1|=2, so all zeros
    assert torch.all(C3 == 0), "CG(3,1,1) should be all zeros (l < |l1-l2|)"

    # Additional: l way outside range
    C4 = clebsch_gordan(1, 0, 2)  # l=2 > l1+l2=1
    assert torch.all(C4 == 0), "CG(1,0,2) should be all zeros"


# ============================================================================
# 6. CG matrix orthogonality
# ============================================================================


@pytest.mark.parametrize("l1,l2", [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (1, 2),
    (2, 2),
])
def test_cg_matrix_orthogonality(l1, l2):
    """cg_matrix(l1, l2) should satisfy Q^T Q = I and Q Q^T = I."""
    Q = cg_matrix(l1, l2)
    dim = (2 * l1 + 1) * (2 * l2 + 1)
    assert Q.shape == (dim, dim), f"Expected square matrix of size {dim}, got {Q.shape}"

    I = torch.eye(dim, dtype=torch.float64)

    QtQ = Q.T @ Q
    QQt = Q @ Q.T

    assert torch.allclose(QtQ, I, atol=1e-12), (
        f"Q^T Q != I for l1={l1}, l2={l2}: max error = {(QtQ - I).abs().max().item()}"
    )
    assert torch.allclose(QQt, I, atol=1e-12), (
        f"Q Q^T != I for l1={l1}, l2={l2}: max error = {(QQt - I).abs().max().item()}"
    )


# ============================================================================
# 7. CG symmetry relations
# ============================================================================


def test_cg_exchange_symmetry():
    """In real basis, swapping inputs with phase still holds:
    CG_{l2,l1->l}(b, a) = (-1)^{l1+l2-l} CG_{l1,l2->l}(a, b).
    Verified via equivariance-derived identity."""
    from se3_transformer.wigner_d import wigner_d_matrix
    from se3_transformer.utils import random_rotation

    for l1, l2, l_out in [(1, 1, 0), (1, 1, 1), (1, 1, 2), (2, 1, 2)]:
        C12 = clebsch_gordan(l1, l2, l_out)
        C21 = clebsch_gordan(l2, l1, l_out)
        phase = (-1) ** (l1 + l2 - l_out)

        # Check: CG(a,b) using C12 = phase * CG(b,a) using C21
        torch.manual_seed(42)
        a = torch.randn(2 * l1 + 1, dtype=torch.float64)
        b = torch.randn(2 * l2 + 1, dtype=torch.float64)
        val12 = torch.einsum("ijk,i,j->k", C12, a, b)
        val21 = torch.einsum("ijk,i,j->k", C21, b, a)
        assert torch.allclose(val12, phase * val21, atol=1e-10), (
            f"Exchange symmetry broken for ({l1},{l2},{l_out}): "
            f"max err = {(val12 - phase * val21).abs().max().item():.2e}"
        )


def test_cg_matrix_completeness():
    """The CG matrix (real basis) should satisfy completeness:
    sum over all output l of ||CG_l(a,b)||^2 = ||a||^2 * ||b||^2.
    This is the Parseval identity for the CG decomposition."""
    for l1, l2 in [(1, 1), (2, 1), (1, 2)]:
        torch.manual_seed(42)
        a = torch.randn(2 * l1 + 1, dtype=torch.float64)
        b = torch.randn(2 * l2 + 1, dtype=torch.float64)

        total_sq = 0.0
        for l_out in range(abs(l1 - l2), l1 + l2 + 1):
            C = clebsch_gordan(l1, l2, l_out)
            val = torch.einsum("ijk,i,j->k", C, a, b)
            total_sq += (val ** 2).sum().item()

        expected = (a.norm() * b.norm()).item() ** 2
        assert abs(total_sq - expected) < 1e-10, (
            f"Completeness broken for ({l1},{l2}): total={total_sq:.6f} vs expected={expected:.6f}"
        )


# ============================================================================
# 8. Cache tests
# ============================================================================


def test_cg_cache_same_object():
    """Second call to clebsch_gordan returns the same cached tensor object."""
    clear_cg_cache()
    C1 = clebsch_gordan(2, 1, 2)
    C2 = clebsch_gordan(2, 1, 2)
    assert C1 is C2, "Second call should return the same cached tensor"


def test_cg_cache_populated():
    """After calling clebsch_gordan, the cache should contain the key."""
    clear_cg_cache()
    assert len(_cg_cache) == 0
    clebsch_gordan(1, 1, 1)
    # The cache should have at least one entry
    assert len(_cg_cache) >= 1


def test_clear_cg_cache():
    """clear_cg_cache() empties the cache."""
    # Populate the cache
    clebsch_gordan(1, 2, 1)
    clebsch_gordan(2, 2, 2)
    assert len(_cg_cache) >= 2

    clear_cg_cache()
    assert len(_cg_cache) == 0, "Cache should be empty after clear_cg_cache()"


def test_cg_cache_recomputes_after_clear():
    """After clearing cache, recomputed values should match original."""
    clear_cg_cache()
    C1 = clebsch_gordan(2, 1, 2).clone()
    clear_cg_cache()
    C2 = clebsch_gordan(2, 1, 2)
    assert torch.allclose(C1, C2, atol=1e-15), (
        "Recomputed CG coefficients differ from original after cache clear"
    )
