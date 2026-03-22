"""Tests for real spherical harmonics implementation."""

import math

import pytest
import torch

from se3_transformer.spherical_harmonics import associated_legendre, spherical_harmonics


# ============================================================================
# Helpers
# ============================================================================


def _unit(x: float, y: float, z: float) -> torch.Tensor:
    """Return a (1, 3) unit-vector tensor in float64."""
    v = torch.tensor([[x, y, z]], dtype=torch.float64)
    v = v / v.norm(dim=-1, keepdim=True)
    return v


# ============================================================================
# 1. Known analytical values
# ============================================================================


class TestAnalyticalValues:
    """Compare against closed-form values of the real spherical harmonics."""

    def test_Y00_at_z_axis(self, analytical_tolerance):
        """Y_0^0 = 1 / (2 * sqrt(pi)) for any direction."""
        expected = 1.0 / (2.0 * math.sqrt(math.pi))
        direction = _unit(0.0, 0.0, 1.0)
        Y = spherical_harmonics(0, direction)
        # index 0 is Y_0^0
        assert abs(Y[0, 0].item() - expected) < analytical_tolerance

    def test_Y00_at_x_axis(self, analytical_tolerance):
        """Y_0^0 = 1 / (2 * sqrt(pi)) regardless of direction."""
        expected = 1.0 / (2.0 * math.sqrt(math.pi))
        direction = _unit(1.0, 0.0, 0.0)
        Y = spherical_harmonics(1, direction)
        assert abs(Y[0, 0].item() - expected) < analytical_tolerance

    def test_Y00_at_random_direction(self, analytical_tolerance):
        """Y_0^0 is constant over S^2."""
        expected = 1.0 / (2.0 * math.sqrt(math.pi))
        direction = _unit(1.0, 2.0, 3.0)
        Y = spherical_harmonics(2, direction)
        assert abs(Y[0, 0].item() - expected) < analytical_tolerance

    def test_Y10_at_z_axis(self, analytical_tolerance):
        """Y_1^0(z-axis) = sqrt(3 / (4*pi))."""
        expected = math.sqrt(3.0 / (4.0 * math.pi))
        direction = _unit(0.0, 0.0, 1.0)
        Y = spherical_harmonics(1, direction)
        # ordering: [Y_0^0, Y_1^{-1}, Y_1^0, Y_1^1] -> index 2
        assert abs(Y[0, 2].item() - expected) < analytical_tolerance

    def test_Y10_at_x_axis(self, analytical_tolerance):
        """Y_1^0(x-axis) = 0 (cos(theta)=0 along equator)."""
        direction = _unit(1.0, 0.0, 0.0)
        Y = spherical_harmonics(1, direction)
        assert abs(Y[0, 2].item()) < analytical_tolerance

    def test_Y11_at_x_axis(self, analytical_tolerance):
        """Y_1^1(x-axis) = sqrt(3 / (4*pi)).

        Y_1^1 = sqrt(2) * N_1^1 * P_1^1(cos theta) * cos(phi)
        At (1,0,0): cos(theta)=0, phi=0
        P_1^1(0) = -sqrt(1-0) = -1  (with Condon-Shortley)
        N_1^1 = sqrt(3/(4*pi) * 0!/2!) = sqrt(3/(8*pi))
        Y_1^1 = sqrt(2) * sqrt(3/(8*pi)) * (-1) * cos(0) = -sqrt(3/(4*pi))
        The magnitude is sqrt(3/(4*pi)); the sign depends on CS phase convention.
        We test the absolute value here.
        """
        expected_mag = math.sqrt(3.0 / (4.0 * math.pi))
        direction = _unit(1.0, 0.0, 0.0)
        Y = spherical_harmonics(1, direction)
        # index 3 is Y_1^1
        assert abs(abs(Y[0, 3].item()) - expected_mag) < analytical_tolerance

    def test_Y1m1_at_y_axis(self, analytical_tolerance):
        """Y_1^{-1}(y-axis) = sqrt(3 / (4*pi)).

        Y_1^{-1} = sqrt(2) * N_1^1 * P_1^1(cos theta) * sin(phi)
        At (0,1,0): cos(theta)=0, phi=pi/2
        P_1^1(0) = -1  (CS phase)
        Y_1^{-1} = sqrt(2) * sqrt(3/(8*pi)) * (-1) * sin(pi/2)
                 = -sqrt(3/(4*pi))
        The absolute magnitude is sqrt(3/(4*pi)).
        """
        expected_mag = math.sqrt(3.0 / (4.0 * math.pi))
        direction = _unit(0.0, 1.0, 0.0)
        Y = spherical_harmonics(1, direction)
        # index 1 is Y_1^{-1}
        assert abs(abs(Y[0, 1].item()) - expected_mag) < analytical_tolerance


# ============================================================================
# 2. Shape tests
# ============================================================================


class TestOutputShapes:
    """Verify that the output tensor has shape (batch, (l_max+1)^2)."""

    @pytest.mark.parametrize(
        "l_max, expected_channels",
        [
            (0, 1),
            (1, 4),
            (2, 9),
            (3, 16),
            (4, 25),
        ],
    )
    def test_shape_batch_10(self, l_max, expected_channels):
        batch = 10
        directions = torch.randn(batch, 3, dtype=torch.float64)
        directions = directions / directions.norm(dim=-1, keepdim=True)
        Y = spherical_harmonics(l_max, directions)
        assert Y.shape == (batch, expected_channels)

    def test_shape_batch_1(self):
        directions = _unit(0.0, 0.0, 1.0)
        Y = spherical_harmonics(2, directions)
        assert Y.shape == (1, 9)

    def test_shape_formula(self):
        """(l_max+1)^2 components for any l_max."""
        for l_max in range(6):
            batch = 5
            directions = torch.randn(batch, 3, dtype=torch.float64)
            directions = directions / directions.norm(dim=-1, keepdim=True)
            Y = spherical_harmonics(l_max, directions)
            assert Y.shape[1] == (l_max + 1) ** 2, f"failed for l_max={l_max}"


# ============================================================================
# 3. Orthonormality (Monte Carlo integration over S^2)
# ============================================================================


class TestOrthonormality:
    """Monte Carlo integration check: integral Y_l1^m1 * Y_l2^m2 dOmega = delta."""

    N_SAMPLES = 10_000
    MC_TOLERANCE = 0.05  # Monte Carlo error is O(1/sqrt(N))

    def _random_sphere(self, n: int) -> torch.Tensor:
        """Uniform random points on S^2 using the normal-vector trick."""
        v = torch.randn(n, 3, dtype=torch.float64)
        return v / v.norm(dim=-1, keepdim=True)

    @pytest.mark.parametrize("l_max", [0, 1, 2, 3])
    def test_orthonormality_diagonal(self, l_max):
        """All diagonal integrals (same l, m) should be approximately 1."""
        directions = self._random_sphere(self.N_SAMPLES)
        Y = spherical_harmonics(l_max, directions)  # (N, (l_max+1)^2)
        n_comp = (l_max + 1) ** 2

        # Monte Carlo: integral Y_i * Y_i dOmega ~ sum(Y_i^2) * (4*pi / N)
        norms = (Y ** 2).mean(dim=0) * 4.0 * math.pi  # (n_comp,)
        for i in range(n_comp):
            assert abs(norms[i].item() - 1.0) < self.MC_TOLERANCE, (
                f"l_max={l_max}, component {i}: norm={norms[i].item():.4f}, expected 1.0"
            )

    @pytest.mark.parametrize("l_max", [1, 2])
    def test_orthonormality_off_diagonal(self, l_max):
        """Off-diagonal integrals (different i, j) should be approximately 0."""
        directions = self._random_sphere(self.N_SAMPLES)
        Y = spherical_harmonics(l_max, directions)  # (N, (l_max+1)^2)
        n_comp = (l_max + 1) ** 2

        # Gram matrix via Monte Carlo
        gram = (Y.T @ Y) / self.N_SAMPLES * 4.0 * math.pi  # (n_comp, n_comp)

        for i in range(n_comp):
            for j in range(i + 1, n_comp):
                assert abs(gram[i, j].item()) < self.MC_TOLERANCE, (
                    f"l_max={l_max}, off-diagonal ({i},{j}): "
                    f"value={gram[i,j].item():.4f}, expected 0.0"
                )


# ============================================================================
# 4. Gradient check
# ============================================================================


class TestGradients:
    """Verify that autograd gradients are correct via torch.autograd.gradcheck."""

    def test_gradcheck_l0(self):
        directions = torch.randn(3, 3, dtype=torch.float64, requires_grad=False)
        directions = (directions / directions.norm(dim=-1, keepdim=True)).detach()
        directions.requires_grad_(True)

        def func(d):
            d_norm = d / d.norm(dim=-1, keepdim=True)
            return spherical_harmonics(0, d_norm)

        assert torch.autograd.gradcheck(func, (directions,), eps=1e-6, atol=1e-5)

    def test_gradcheck_l1(self):
        directions = torch.randn(4, 3, dtype=torch.float64, requires_grad=False)
        directions = (directions / directions.norm(dim=-1, keepdim=True)).detach()
        directions.requires_grad_(True)

        def func(d):
            d_norm = d / d.norm(dim=-1, keepdim=True)
            return spherical_harmonics(1, d_norm)

        assert torch.autograd.gradcheck(func, (directions,), eps=1e-6, atol=1e-5)

    def test_gradcheck_l2(self):
        directions = torch.randn(3, 3, dtype=torch.float64, requires_grad=False)
        directions = (directions / directions.norm(dim=-1, keepdim=True)).detach()
        directions.requires_grad_(True)

        def func(d):
            d_norm = d / d.norm(dim=-1, keepdim=True)
            return spherical_harmonics(2, d_norm)

        assert torch.autograd.gradcheck(func, (directions,), eps=1e-6, atol=1e-5)


# ============================================================================
# 5. Edge cases
# ============================================================================


class TestEdgeCases:
    """Test numerically sensitive directions and degenerate batches."""

    def test_north_pole(self, analytical_tolerance):
        """North pole (0,0,1) should produce well-defined finite values."""
        direction = _unit(0.0, 0.0, 1.0)
        Y = spherical_harmonics(3, direction)
        assert torch.isfinite(Y).all(), "NaN or Inf at north pole"

    def test_south_pole(self, analytical_tolerance):
        """South pole (0,0,-1) should produce well-defined finite values."""
        direction = _unit(0.0, 0.0, -1.0)
        Y = spherical_harmonics(3, direction)
        assert torch.isfinite(Y).all(), "NaN or Inf at south pole"

    def test_south_pole_Y00(self, analytical_tolerance):
        """Y_0^0 at south pole equals 1/(2*sqrt(pi))."""
        expected = 1.0 / (2.0 * math.sqrt(math.pi))
        direction = _unit(0.0, 0.0, -1.0)
        Y = spherical_harmonics(1, direction)
        assert abs(Y[0, 0].item() - expected) < analytical_tolerance

    def test_south_pole_Y10(self, analytical_tolerance):
        """Y_1^0(south pole) = -sqrt(3/(4*pi))."""
        expected = -math.sqrt(3.0 / (4.0 * math.pi))
        direction = _unit(0.0, 0.0, -1.0)
        Y = spherical_harmonics(1, direction)
        assert abs(Y[0, 2].item() - expected) < analytical_tolerance

    @pytest.mark.parametrize(
        "x, y",
        [
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, 0.0),
            (0.0, -1.0),
            (1.0 / math.sqrt(2), 1.0 / math.sqrt(2)),
        ],
    )
    def test_equator_finite(self, x, y):
        """Points on the equator (z=0) must yield finite harmonics."""
        direction = torch.tensor([[x, y, 0.0]], dtype=torch.float64)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        Y = spherical_harmonics(3, direction)
        assert torch.isfinite(Y).all(), f"NaN or Inf at equator point ({x},{y},0)"

    def test_equator_Y10_is_zero(self, analytical_tolerance):
        """Y_1^0 = 0 anywhere on the equator (cos theta = 0)."""
        for phi_deg in [0, 45, 90, 135, 180, 225, 270, 315]:
            phi = math.radians(phi_deg)
            direction = torch.tensor(
                [[math.cos(phi), math.sin(phi), 0.0]], dtype=torch.float64
            )
            Y = spherical_harmonics(1, direction)
            assert abs(Y[0, 2].item()) < analytical_tolerance, (
                f"Y_1^0 != 0 at equator phi={phi_deg} deg"
            )

    def test_batch_size_1(self):
        """Batch size 1 should work and return shape (1, n_components)."""
        direction = _unit(1.0, 2.0, 3.0)
        Y = spherical_harmonics(2, direction)
        assert Y.shape == (1, 9)
        assert torch.isfinite(Y).all()

    def test_large_batch(self):
        """Large batches should not cause errors."""
        batch = 1024
        directions = torch.randn(batch, 3, dtype=torch.float64)
        directions = directions / directions.norm(dim=-1, keepdim=True)
        Y = spherical_harmonics(4, directions)
        assert Y.shape == (batch, 25)
        assert torch.isfinite(Y).all()


# ============================================================================
# 6. Transformation law (requires WignerD — tested in integration)
# ============================================================================


@pytest.mark.skip(
    reason="Requires WignerD matrices; covered by integration tests in test_wigner_d.py"
)
class TestTransformationLaw:
    """Y_l^m(R^{-1} n) = sum_{m'} D^(l)_{m'm}(R) Y_l^{m'}(n)."""

    def test_rotation_equivariance_l1(self):
        raise NotImplementedError

    def test_rotation_equivariance_l2(self):
        raise NotImplementedError


# ============================================================================
# Associated Legendre polynomial unit tests
# ============================================================================


class TestAssociatedLegendre:
    """Basic sanity checks for associated_legendre()."""

    def test_P00(self, analytical_tolerance):
        """P_0^0(x) = 1 for all x."""
        x = torch.linspace(-1.0, 1.0, 20, dtype=torch.float64)
        P = associated_legendre(0, x)
        assert torch.allclose(P[(0, 0)], torch.ones_like(x), atol=analytical_tolerance)

    def test_P10(self, analytical_tolerance):
        """P_1^0(x) = x (no CS phase for m=0)."""
        x = torch.linspace(-1.0, 1.0, 20, dtype=torch.float64)
        P = associated_legendre(1, x)
        assert torch.allclose(P[(1, 0)], x, atol=analytical_tolerance)

    def test_P11(self, analytical_tolerance):
        """P_1^1(x) = -sqrt(1-x^2) with Condon-Shortley phase."""
        x = torch.linspace(-0.9, 0.9, 20, dtype=torch.float64)
        P = associated_legendre(1, x)
        expected = -torch.sqrt(1.0 - x * x)
        assert torch.allclose(P[(1, 1)], expected, atol=analytical_tolerance)

    def test_P20(self, analytical_tolerance):
        """P_2^0(x) = (3x^2 - 1) / 2."""
        x = torch.linspace(-1.0, 1.0, 20, dtype=torch.float64)
        P = associated_legendre(2, x)
        expected = (3.0 * x * x - 1.0) / 2.0
        assert torch.allclose(P[(2, 0)], expected, atol=analytical_tolerance)

    def test_keys_present(self):
        """All (l, m) pairs with 0 <= m <= l must be present."""
        l_max = 4
        x = torch.zeros(5, dtype=torch.float64)
        P = associated_legendre(l_max, x)
        for l in range(l_max + 1):
            for m in range(l + 1):
                assert (l, m) in P, f"Missing key ({l}, {m})"

    def test_shape_preserved(self):
        """Output tensors should have the same shape as the input x."""
        x = torch.randn(7, dtype=torch.float64)
        P = associated_legendre(3, x)
        for key, val in P.items():
            assert val.shape == x.shape, f"Shape mismatch for key {key}"
