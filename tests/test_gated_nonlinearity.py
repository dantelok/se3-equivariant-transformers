"""Tests for GatedNonlinearity: equivariance, edge cases, and gradient correctness."""

import pytest
import torch
import torch.nn as nn

from se3_transformer.gated_nonlinearity import GatedNonlinearity
from se3_transformer.utils import IrrepStructure, random_rotation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_features(irreps: IrrepStructure, batch: int, dtype=torch.float64):
    return torch.randn(batch, irreps.total_dim, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Equivariance (norm mode): sigma(D(R)x) == D(R) sigma(x)
# ---------------------------------------------------------------------------


class TestEquivarianceNormMode:
    """Norm-mode nonlinearity must be SO(3)-equivariant."""

    def test_equivariance_norm(self, apply_wigner_d):
        irreps = IrrepStructure([(2, 0), (3, 1), (1, 2)])
        gn = GatedNonlinearity(irreps, mode="norm").to(torch.float64)
        gn.eval()

        batch = 4
        n_rot = 50
        tol = 1e-5

        x = _random_features(irreps, batch)
        rotations = random_rotation(batch_size=n_rot, dtype=torch.float64)

        max_err = 0.0
        for i in range(n_rot):
            R = rotations[i : i + 1]

            x_rot = apply_wigner_d(x, irreps, R)

            with torch.no_grad():
                out_of_rotated = gn(x_rot)
                out_then_rotated = apply_wigner_d(gn(x), irreps, R)

            err = (out_of_rotated - out_then_rotated).abs().max().item()
            max_err = max(max_err, err)

        assert max_err < tol, (
            f"Norm-mode equivariance violated: max error {max_err:.2e} >= tol {tol:.2e}"
        )


# ---------------------------------------------------------------------------
# 2. Equivariance (gate mode): same test with gated input
# ---------------------------------------------------------------------------


class TestEquivarianceGateMode:
    """Gate-mode nonlinearity must be SO(3)-equivariant."""

    def test_equivariance_gate(self, apply_wigner_d):
        # Output irreps (without gate scalars)
        irreps_out = IrrepStructure([(2, 0), (3, 1), (1, 2)])
        # Input irreps include gate scalars
        irreps_in = irreps_out.with_gates()

        gn = GatedNonlinearity(irreps_out, mode="gate").to(torch.float64)
        gn.eval()

        batch = 4
        n_rot = 50
        tol = 1e-5

        x = _random_features(irreps_in, batch)
        rotations = random_rotation(batch_size=n_rot, dtype=torch.float64)

        max_err = 0.0
        for i in range(n_rot):
            R = rotations[i : i + 1]

            # Only the l>0 blocks of the input transform under rotation;
            # gate scalars (l=0) transform trivially (they are invariant).
            x_rot = apply_wigner_d(x, irreps_in, R)

            with torch.no_grad():
                out_of_rotated = gn(x_rot)
                out_then_rotated = apply_wigner_d(gn(x), irreps_out, R)

            err = (out_of_rotated - out_then_rotated).abs().max().item()
            max_err = max(max_err, err)

        assert max_err < tol, (
            f"Gate-mode equivariance violated: max error {max_err:.2e} >= tol {tol:.2e}"
        )


# ---------------------------------------------------------------------------
# 3. Zero-norm edge case: features with ||f^l|| = 0 produce zero output (no NaN)
# ---------------------------------------------------------------------------


class TestZeroNormEdgeCase:
    """Features with zero norm must not produce NaN in norm mode."""

    def test_zero_norm_no_nan(self):
        irreps = IrrepStructure([(2, 0), (3, 1), (1, 2)])
        gn = GatedNonlinearity(irreps, mode="norm").to(torch.float64)
        gn.eval()

        batch = 8
        # Create features with exactly zero norm for l>0 blocks
        x = torch.zeros(batch, irreps.total_dim, dtype=torch.float64)
        # Give l=0 non-zero values so the test is not trivially all-zero
        s0 = irreps.slice(0)
        x[:, s0] = torch.randn(batch, irreps.num_irreps(0), dtype=torch.float64)

        with torch.no_grad():
            out = gn(x)

        assert not out.isnan().any(), "NaN detected in output for zero-norm higher-degree features"
        assert not out.isinf().any(), "Inf detected in output for zero-norm higher-degree features"

        # Higher-degree outputs should be zero when input is zero
        for n, l in irreps.irreps:
            if l > 0:
                sl = irreps.slice(l)
                assert out[:, sl].abs().max().item() == 0.0, (
                    f"l={l} output should be zero when input norm is zero"
                )

    def test_near_zero_norm_stable(self):
        """Near-zero but non-zero norm should not explode."""
        irreps = IrrepStructure([(1, 1), (1, 2)])
        gn = GatedNonlinearity(irreps, mode="norm").to(torch.float64)
        gn.eval()

        batch = 4
        x = torch.full((batch, irreps.total_dim), 1e-15, dtype=torch.float64)

        with torch.no_grad():
            out = gn(x)

        assert not out.isnan().any(), "NaN for near-zero-norm input"
        assert not out.isinf().any(), "Inf for near-zero-norm input"


# ---------------------------------------------------------------------------
# 4. l=0 activation: scalar features pass through SiLU correctly
# ---------------------------------------------------------------------------


class TestScalarActivation:
    """l=0 scalars should be passed through the pointwise activation."""

    def test_l0_passthrough_norm_mode(self):
        irreps = IrrepStructure([(4, 0)])
        gn = GatedNonlinearity(irreps, mode="norm").to(torch.float64)
        gn.eval()

        batch = 8
        x = _random_features(irreps, batch)

        with torch.no_grad():
            out = gn(x)

        expected = torch.nn.functional.silu(x)
        assert torch.allclose(out, expected, atol=1e-12), (
            "l=0 scalar output does not match SiLU(x)"
        )

    def test_l0_passthrough_gate_mode(self):
        """In gate mode with only scalars (no l>0), output equals activation(x)."""
        irreps = IrrepStructure([(4, 0)])
        gn = GatedNonlinearity(irreps, mode="gate").to(torch.float64)
        gn.eval()

        # with_gates() for scalars-only returns the same structure (no gate needed)
        batch = 8
        x = _random_features(irreps, batch)

        with torch.no_grad():
            out = gn(x)

        expected = torch.nn.functional.silu(x)
        assert torch.allclose(out, expected, atol=1e-12), (
            "l=0 scalar output in gate mode does not match SiLU(x)"
        )

    def test_l0_in_mixed_irreps_norm_mode(self):
        """Scalar block in mixed irreps should equal SiLU applied to that block."""
        irreps = IrrepStructure([(3, 0), (2, 1)])
        gn = GatedNonlinearity(irreps, mode="norm").to(torch.float64)
        gn.eval()

        batch = 8
        x = _random_features(irreps, batch)
        s0 = irreps.slice(0)

        with torch.no_grad():
            out = gn(x)

        expected_l0 = torch.nn.functional.silu(x[:, s0])
        assert torch.allclose(out[:, s0], expected_l0, atol=1e-12), (
            "l=0 block in mixed-irrep norm mode output does not match SiLU"
        )


# ---------------------------------------------------------------------------
# 5. Gate scalars consumed: gate mode output has fewer dimensions than input
# ---------------------------------------------------------------------------


class TestGateScalarsConsumed:
    """In gate mode the output dimension equals irreps.total_dim (gate scalars removed)."""

    def test_output_dim_smaller_than_input(self):
        irreps_out = IrrepStructure([(2, 0), (3, 1), (1, 2)])
        irreps_in = irreps_out.with_gates()

        assert irreps_in.total_dim > irreps_out.total_dim, (
            "with_gates() should add extra scalar dimensions"
        )

        gn = GatedNonlinearity(irreps_out, mode="gate").to(torch.float64)
        gn.eval()

        batch = 8
        x = _random_features(irreps_in, batch)

        with torch.no_grad():
            out = gn(x)

        assert out.shape == (batch, irreps_out.total_dim), (
            f"Expected output shape {(batch, irreps_out.total_dim)}, got {out.shape}"
        )

    def test_n_gate_scalars_matches_nonscalar_channels(self):
        """n_gate_scalars equals the total number of non-scalar channels."""
        irreps = IrrepStructure([(2, 0), (3, 1), (1, 2)])
        expected_gates = 3 + 1  # 3 l=1 channels + 1 l=2 channel
        assert irreps.n_gate_scalars == expected_gates, (
            f"Expected {expected_gates} gate scalars, got {irreps.n_gate_scalars}"
        )

    def test_input_irreps_property(self):
        """input_irreps property returns with_gates() in gate mode and plain irreps in norm mode."""
        irreps = IrrepStructure([(2, 0), (3, 1), (1, 2)])

        gn_gate = GatedNonlinearity(irreps, mode="gate")
        gn_norm = GatedNonlinearity(irreps, mode="norm")

        assert gn_gate.input_irreps == irreps.with_gates()
        assert gn_norm.input_irreps == irreps


# ---------------------------------------------------------------------------
# 6. Gradient check: including through norm computation
# ---------------------------------------------------------------------------


class TestGradientCheck:
    """Verify backward pass via torch.autograd.gradcheck."""

    def test_gradcheck_norm_mode(self):
        """gradcheck for norm mode (includes division through norm)."""
        irreps = IrrepStructure([(2, 0), (1, 1)])
        gn = GatedNonlinearity(irreps, mode="norm", eps=1e-8).to(torch.float64)
        gn.eval()

        batch = 2
        # Avoid near-zero values to keep gradients well-conditioned
        x = torch.randn(batch, irreps.total_dim, dtype=torch.float64)
        x = x + torch.sign(x) * 0.5  # push away from zero
        x.requires_grad_(True)

        result = torch.autograd.gradcheck(
            gn,
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_gradcheck_gate_mode(self):
        """gradcheck for gate mode."""
        irreps_out = IrrepStructure([(2, 0), (1, 1)])
        irreps_in = irreps_out.with_gates()
        gn = GatedNonlinearity(irreps_out, mode="gate").to(torch.float64)
        gn.eval()

        batch = 2
        x = torch.randn(batch, irreps_in.total_dim, dtype=torch.float64)
        x.requires_grad_(True)

        result = torch.autograd.gradcheck(
            gn,
            (x,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
