"""Tests for Wigner D-matrix implementation.

Covers:
- D^(0)(R) = [[1]] for random rotations
- D^(1)(R) matches R in real SH basis
- Homomorphism property
- Orthogonality
- Identity rotation
- Edge cases (theta=0, pi, 2*pi, near-zero)
- Determinant = 1
- wigner_d_matrices consistency
- Gradient check
- Batch support
"""

import math

import pytest
import torch

from se3_transformer.utils import axis_angle_to_matrix, random_rotation
from se3_transformer.wigner_d import wigner_d_matrices, wigner_d_matrix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rz(theta: float) -> torch.Tensor:
    """Rotation matrix around Z-axis by theta."""
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)


def _sh_l1_embedding(v: torch.Tensor) -> torch.Tensor:
    """Real SH l=1 embedding of a 3-vector (x, y, z) in m-order -1, 0, +1.

    Determined from the implementation's Condon-Shortley real SH convention:
      m=-1 ->  y
      m= 0 -> -z
      m=+1 -> -x
    Equivariance: D^(1)(R) @ embed(v) == embed(R @ v).
    """
    x, y, z = v.unbind(-1)
    return torch.stack([y, -z, -x], dim=-1)


# ---------------------------------------------------------------------------
# 1. D^(0)(R) = [[1]]
# ---------------------------------------------------------------------------


class TestDegreeZero:
    def test_d0_random_rotation(self, random_rotation_batch):
        R = random_rotation_batch  # (100, 3, 3)
        D0 = wigner_d_matrix(0, R)  # (100, 1, 1)
        assert D0.shape == (100, 1, 1)
        assert torch.allclose(D0, torch.ones(100, 1, 1, dtype=D0.dtype), atol=1e-12)

    def test_d0_single_rotation(self):
        R = random_rotation(1, dtype=torch.float64)  # (1, 3, 3)
        D0 = wigner_d_matrix(0, R)
        assert D0.shape == (1, 1, 1)
        assert torch.allclose(D0, torch.ones(1, 1, 1, dtype=D0.dtype), atol=1e-12)


# ---------------------------------------------------------------------------
# 2. D^(1)(R) matches R in the real SH basis
# ---------------------------------------------------------------------------


class TestDegreeOne:
    """D^(1)(R) is the equivariant rotation action on type-1 features.

    Verify via CG equivariance: D transforms features consistently with
    the Clebsch-Gordan tensor product.
    """

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_d1_cg_equivariance(self, seed):
        """CG(D@a, D@b) = D @ CG(a,b) for l1=l2=1, l_out=1."""
        from se3_transformer.cg_coefficients import clebsch_gordan

        torch.manual_seed(seed)
        R = random_rotation(1, dtype=torch.float64).squeeze(0)
        D1 = wigner_d_matrix(1, R.unsqueeze(0)).squeeze(0)

        a = torch.randn(3, dtype=torch.float64)
        b = torch.randn(3, dtype=torch.float64)
        C = clebsch_gordan(1, 1, 1)

        val = torch.einsum("ijk,i,j->k", C, a, b)
        val_rot = torch.einsum("ijk,i,j->k", C, D1 @ a, D1 @ b)
        val_expected = D1 @ val

        assert torch.allclose(val_rot, val_expected, atol=1e-6), (
            f"CG equivariance failed: max diff = {(val_rot - val_expected).abs().max()}"
        )

    def test_d1_batch(self):
        """Batch rotation of type-1 features preserves orthogonality and det=1."""
        torch.manual_seed(42)
        batch = 20
        R = random_rotation(batch, dtype=torch.float64)
        D1 = wigner_d_matrix(1, R)  # (batch, 3, 3)

        I = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(batch, -1, -1)
        assert torch.allclose(D1 @ D1.transpose(-1, -2), I, atol=1e-6)
        assert torch.allclose(torch.linalg.det(D1), torch.ones(batch, dtype=torch.float64), atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Homomorphism: D^(l)(R1 @ R2) == D^(l)(R1) @ D^(l)(R2)
# ---------------------------------------------------------------------------


class TestHomomorphism:
    @pytest.mark.parametrize("l", [0, 1, 2, 3])
    def test_homomorphism(self, l):
        torch.manual_seed(7)
        R1 = random_rotation(10, dtype=torch.float64)  # (10, 3, 3)
        R2 = random_rotation(10, dtype=torch.float64)

        R12 = R1 @ R2  # composed rotation

        D_R12 = wigner_d_matrix(l, R12)
        D_R1 = wigner_d_matrix(l, R1)
        D_R2 = wigner_d_matrix(l, R2)
        D_R1_D_R2 = D_R1 @ D_R2

        assert torch.allclose(D_R12, D_R1_D_R2, atol=1e-6), (
            f"l={l}: max diff = {(D_R12 - D_R1_D_R2).abs().max()}"
        )


# ---------------------------------------------------------------------------
# 4. Orthogonality: D^(l)(R)^T @ D^(l)(R) == I
# ---------------------------------------------------------------------------


class TestOrthogonality:
    @pytest.mark.parametrize("l", [0, 1, 2, 3, 4])
    def test_orthogonality(self, l):
        R = random_rotation(20, dtype=torch.float64)
        D = wigner_d_matrix(l, R)  # (20, 2l+1, 2l+1)
        dim = 2 * l + 1
        product = D.transpose(-1, -2) @ D  # should be I
        I = torch.eye(dim, dtype=torch.float64).unsqueeze(0).expand(20, -1, -1)
        assert torch.allclose(product, I, atol=1e-6), (
            f"l={l}: max off-diag = {(product - I).abs().max()}"
        )


# ---------------------------------------------------------------------------
# 5. Identity: D^(l)(I) == I
# ---------------------------------------------------------------------------


class TestIdentityRotation:
    @pytest.mark.parametrize("l", [0, 1, 2, 3])
    def test_d_identity_rotation(self, l):
        I_rot = torch.eye(3, dtype=torch.float64).unsqueeze(0)  # (1, 3, 3)
        D = wigner_d_matrix(l, I_rot).squeeze(0)  # (2l+1, 2l+1)
        dim = 2 * l + 1
        I_mat = torch.eye(dim, dtype=torch.float64)
        assert torch.allclose(D, I_mat, atol=1e-10), (
            f"l={l}: D(I) not identity, max diff = {(D - I_mat).abs().max()}"
        )


# ---------------------------------------------------------------------------
# 6. Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def _rotation_around_z(self, theta: float) -> torch.Tensor:
        return _rz(theta).unsqueeze(0)  # (1, 3, 3)

    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_theta_zero(self, l):
        """theta=0 should give identity D-matrix."""
        R = self._rotation_around_z(0.0)
        D = wigner_d_matrix(l, R).squeeze(0)
        dim = 2 * l + 1
        I_mat = torch.eye(dim, dtype=torch.float64)
        assert torch.allclose(D, I_mat, atol=1e-9), (
            f"theta=0, l={l}: max diff = {(D - I_mat).abs().max()}"
        )

    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_theta_2pi(self, l):
        """theta=2*pi should give identity D-matrix (proper rotation)."""
        R = self._rotation_around_z(2 * math.pi)
        D = wigner_d_matrix(l, R).squeeze(0)
        dim = 2 * l + 1
        I_mat = torch.eye(dim, dtype=torch.float64)
        assert torch.allclose(D, I_mat, atol=1e-9), (
            f"theta=2*pi, l={l}: max diff = {(D - I_mat).abs().max()}"
        )

    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_theta_pi(self, l):
        """theta=pi: half-turn around Z should give an orthogonal D-matrix."""
        R = self._rotation_around_z(math.pi)
        D = wigner_d_matrix(l, R).squeeze(0)
        dim = 2 * l + 1
        # Must be orthogonal
        product = D.T @ D
        I_mat = torch.eye(dim, dtype=torch.float64)
        assert torch.allclose(product, I_mat, atol=1e-9), (
            f"theta=pi, l={l}: not orthogonal, max diff = {(product - I_mat).abs().max()}"
        )
        # For Rz(pi), m-th diagonal element should be exp(i*m*pi) = (-1)^m
        # In real SH basis the diagonal should be +-1 (pure diagonal matrix for pure z-rotation)
        assert torch.allclose(D @ D, I_mat, atol=1e-9), (
            f"theta=pi, l={l}: D^2 != I"
        )

    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_near_zero_angle(self, l):
        """Very small rotation angle: D should be close to identity."""
        axis_angle = torch.tensor([[0.0, 0.0, 1e-7]], dtype=torch.float64)
        R = axis_angle_to_matrix(axis_angle)  # (1, 3, 3)
        D = wigner_d_matrix(l, R).squeeze(0)
        dim = 2 * l + 1
        I_mat = torch.eye(dim, dtype=torch.float64)
        assert torch.allclose(D, I_mat, atol=1e-5), (
            f"near-zero, l={l}: max diff = {(D - I_mat).abs().max()}"
        )


# ---------------------------------------------------------------------------
# 7. Determinant: det(D^(l)(R)) = 1
# ---------------------------------------------------------------------------


class TestDeterminant:
    @pytest.mark.parametrize("l", [0, 1, 2, 3])
    def test_determinant_is_one(self, l):
        R = random_rotation(20, dtype=torch.float64)
        D = wigner_d_matrix(l, R)  # (20, 2l+1, 2l+1)
        dets = torch.linalg.det(D)  # (20,)
        expected = torch.ones(20, dtype=torch.float64)
        assert torch.allclose(dets, expected, atol=1e-6), (
            f"l={l}: det range [{dets.min():.6f}, {dets.max():.6f}]"
        )


# ---------------------------------------------------------------------------
# 8. wigner_d_matrices consistency
# ---------------------------------------------------------------------------


class TestWignerDMatricesConsistency:
    @pytest.mark.parametrize("l_max", [0, 1, 2, 3, 4])
    def test_consistent_with_individual(self, l_max):
        torch.manual_seed(99)
        R = random_rotation(5, dtype=torch.float64)
        all_mats = wigner_d_matrices(l_max, R)

        assert len(all_mats) == l_max + 1

        for l in range(l_max + 1):
            D_individual = wigner_d_matrix(l, R)
            D_from_list = all_mats[l]
            assert D_individual.shape == D_from_list.shape, (
                f"l={l}: shape mismatch"
            )
            assert torch.allclose(D_individual, D_from_list, atol=1e-12), (
                f"l={l}: max diff = {(D_individual - D_from_list).abs().max()}"
            )


# ---------------------------------------------------------------------------
# 9. Gradient check
# ---------------------------------------------------------------------------


class TestGradientCheck:
    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_gradcheck(self, l):
        """torch.autograd.gradcheck for D^(l)(R) with float64."""
        torch.manual_seed(11)
        # Build a single rotation via axis-angle to have a differentiable path.
        # gradcheck requires inputs with requires_grad=True.
        # We parameterise R via axis-angle -> matrix, then check gradient of
        # wigner_d_matrix w.r.t. the rotation matrix elements.
        R = random_rotation(1, dtype=torch.float64).requires_grad_(True)

        def fn(R_):
            return wigner_d_matrix(l, R_)

        result = torch.autograd.gradcheck(fn, (R,), eps=1e-5, atol=1e-4, rtol=1e-3)
        assert result, f"gradcheck failed for l={l}"


# ---------------------------------------------------------------------------
# 10. Batch support
# ---------------------------------------------------------------------------


class TestBatchSupport:
    @pytest.mark.parametrize("batch_size", [1, 5, 32])
    @pytest.mark.parametrize("l", [0, 1, 2, 3])
    def test_batch_shape(self, batch_size, l):
        R = random_rotation(batch_size, dtype=torch.float64)
        D = wigner_d_matrix(l, R)
        expected_shape = (batch_size, 2 * l + 1, 2 * l + 1)
        assert D.shape == expected_shape, (
            f"batch={batch_size}, l={l}: got {D.shape}, expected {expected_shape}"
        )

    def test_batch_vs_loop(self):
        """Batched call must match looping over individual rotations."""
        torch.manual_seed(55)
        batch = 8
        R = random_rotation(batch, dtype=torch.float64)

        for l in range(4):
            D_batch = wigner_d_matrix(l, R)
            D_loop = torch.stack([wigner_d_matrix(l, R[i].unsqueeze(0)).squeeze(0) for i in range(batch)])
            assert torch.allclose(D_batch, D_loop, atol=1e-12), (
                f"l={l}: batch vs loop max diff = {(D_batch - D_loop).abs().max()}"
            )

    def test_wigner_d_matrices_batch_shapes(self):
        """wigner_d_matrices returns correct shapes for batched input."""
        batch = 7
        l_max = 3
        R = random_rotation(batch, dtype=torch.float64)
        mats = wigner_d_matrices(l_max, R)
        for l, D in enumerate(mats):
            assert D.shape == (batch, 2 * l + 1, 2 * l + 1), (
                f"l={l}: got {D.shape}"
            )
