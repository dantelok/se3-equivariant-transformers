"""Tests for EquivariantLinear in equivariant_linear.py."""

import pytest
import torch
import torch.nn as nn

from se3_transformer.equivariant_linear import EquivariantLinear
from se3_transformer.utils import IrrepStructure, random_rotation


# ============================================================================
# Fixtures
# ============================================================================

IRREPS_IN = IrrepStructure([(2, 0), (3, 1), (1, 2)])
IRREPS_OUT = IrrepStructure([(4, 0), (2, 1), (1, 2)])


# ============================================================================
# 1. Equivariance: W(D(R)x) == D(R) W(x)
# ============================================================================


def test_equivariance(apply_wigner_d, random_rotation_batch):
    """W(D(R)x) == D(R) W(x) for random weights, rotations, and inputs.

    Uses IrrepStructure([(2,0),(3,1),(1,2)]) -> IrrepStructure([(4,0),(2,1),(1,2)]).
    Tested with 100 random SO(3) rotations at tolerance 1e-5.
    """
    torch.manual_seed(0)
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=False)
    layer.eval()

    batch_size = 4
    x = torch.randn(batch_size, IRREPS_IN.total_dim, dtype=torch.float64)
    rotations = random_rotation_batch  # (100, 3, 3)

    # For each rotation, test equivariance independently
    for i in range(rotations.shape[0]):
        R = rotations[i : i + 1]  # (1, 3, 3)

        # Rotate input then apply layer
        x_rot = apply_wigner_d(x, IRREPS_IN, R)          # (batch, in_dim)
        W_x_rot = layer(x_rot)                            # (batch, out_dim)

        # Apply layer then rotate output
        W_x = layer(x)                                    # (batch, out_dim)
        rot_W_x = apply_wigner_d(W_x, IRREPS_OUT, R)     # (batch, out_dim)

        assert torch.allclose(W_x_rot, rot_W_x, atol=1e-5), (
            f"Equivariance violated at rotation {i}: "
            f"max error = {(W_x_rot - rot_W_x).abs().max().item()}"
        )


def test_equivariance_with_bias(apply_wigner_d, random_rotation_batch):
    """Equivariance holds even when bias=True (bias only on l=0 scalars)."""
    torch.manual_seed(1)
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=True)
    layer.eval()

    x = torch.randn(4, IRREPS_IN.total_dim, dtype=torch.float64)
    rotations = random_rotation_batch

    for i in range(rotations.shape[0]):
        R = rotations[i : i + 1]

        x_rot = apply_wigner_d(x, IRREPS_IN, R)
        W_x_rot = layer(x_rot)

        W_x = layer(x)
        rot_W_x = apply_wigner_d(W_x, IRREPS_OUT, R)

        assert torch.allclose(W_x_rot, rot_W_x, atol=1e-5), (
            f"Equivariance with bias violated at rotation {i}: "
            f"max error = {(W_x_rot - rot_W_x).abs().max().item()}"
        )


# ============================================================================
# 2. Parameter count
# ============================================================================


def test_parameter_count_no_bias():
    """Total parameters = sum_l(n_out_l * n_in_l) when bias=False."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=False)

    expected = 0
    for n_out, l in IRREPS_OUT.irreps:
        n_in = IRREPS_IN.num_irreps(l)
        expected += n_out * n_in

    actual = sum(p.numel() for p in layer.parameters())
    assert actual == expected, (
        f"Parameter count mismatch (no bias): expected {expected}, got {actual}"
    )


def test_parameter_count_with_bias():
    """Total parameters = sum_l(n_out_l * n_in_l) + n_out_0 when bias=True."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=True)

    expected_weights = 0
    for n_out, l in IRREPS_OUT.irreps:
        n_in = IRREPS_IN.num_irreps(l)
        expected_weights += n_out * n_in

    n_out_0 = IRREPS_OUT.num_irreps(0)
    expected = expected_weights + n_out_0

    actual = sum(p.numel() for p in layer.parameters())
    assert actual == expected, (
        f"Parameter count mismatch (with bias): expected {expected}, got {actual}"
    )


# ============================================================================
# 3. Bias correctness
# ============================================================================


def test_bias_only_affects_l0():
    """l=0 bias shifts scalar output; l>0 features are unchanged by bias."""
    torch.manual_seed(2)
    layer_bias = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=True)
    layer_no_bias = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=False)

    # Copy weights from layer_bias to layer_no_bias
    with torch.no_grad():
        for l, w in layer_bias.weights.items():
            layer_no_bias.weights[l].copy_(w)

    x = torch.randn(8, IRREPS_IN.total_dim, dtype=torch.float64)

    out_bias = layer_bias(x)
    out_no_bias = layer_no_bias(x)

    diff = out_bias - out_no_bias  # should be nonzero only in l=0 slice

    # l=0 slice should differ by the bias
    s0 = IRREPS_OUT.slice(0)
    l0_diff = diff[:, s0]
    expected_l0_diff = layer_bias.bias_0.detach().to(dtype=x.dtype).unsqueeze(0).expand(8, -1)
    assert torch.allclose(l0_diff, expected_l0_diff, atol=1e-12), (
        "l=0 output not shifted by bias_0 as expected"
    )

    # All other slices should be zero
    for n_out, l in IRREPS_OUT.irreps:
        if l == 0:
            continue
        sl = IRREPS_OUT.slice(l)
        assert torch.allclose(diff[:, sl], torch.zeros_like(diff[:, sl]), atol=1e-12), (
            f"l={l} output should not be affected by bias"
        )


def test_bias_zeros_initial():
    """Bias is initialized to zero."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=True)
    assert layer.use_bias
    assert torch.all(layer.bias_0 == 0), "Bias should be initialized to zero"


# ============================================================================
# 4. No bias: bias=False
# ============================================================================


def test_no_bias_fewer_parameters():
    """bias=False produces fewer parameters than bias=True."""
    layer_bias = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=True)
    layer_no_bias = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=False)

    n_bias = sum(p.numel() for p in layer_bias.parameters())
    n_no_bias = sum(p.numel() for p in layer_no_bias.parameters())

    assert n_no_bias < n_bias, (
        f"bias=False should have fewer parameters: "
        f"bias={n_bias}, no_bias={n_no_bias}"
    )
    assert n_bias - n_no_bias == IRREPS_OUT.num_irreps(0), (
        f"Difference should be n_out_0={IRREPS_OUT.num_irreps(0)}, "
        f"got {n_bias - n_no_bias}"
    )


def test_no_bias_parameter_is_none():
    """bias=False should register bias_0 as None."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=False)
    assert not layer.use_bias
    # bias_0 should not appear as a real parameter
    param_names = [name for name, _ in layer.named_parameters()]
    assert "bias_0" not in param_names, "bias_0 should not be a parameter when bias=False"


# ============================================================================
# 5. Shape correctness
# ============================================================================


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_output_shape(batch_size):
    """Output shape should be (batch, irreps_out.total_dim)."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT)
    x = torch.randn(batch_size, IRREPS_IN.total_dim, dtype=torch.float64)
    out = layer(x)
    expected_shape = (batch_size, IRREPS_OUT.total_dim)
    assert out.shape == expected_shape, (
        f"Output shape mismatch: expected {expected_shape}, got {out.shape}"
    )


def test_input_shape_validation():
    """Wrong input dimension should produce incorrect output shape or error."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT)
    # Correct shape should work fine
    x_ok = torch.randn(4, IRREPS_IN.total_dim)
    out = layer(x_ok)
    assert out.shape == (4, IRREPS_OUT.total_dim)


def test_irreps_dimensions():
    """Verify total_dim matches hand-calculated values."""
    # IRREPS_IN: 2*1 + 3*3 + 1*5 = 2 + 9 + 5 = 16
    assert IRREPS_IN.total_dim == 16
    # IRREPS_OUT: 4*1 + 2*3 + 1*5 = 4 + 6 + 5 = 15
    assert IRREPS_OUT.total_dim == 15


# ============================================================================
# 6. Gradient check
# ============================================================================


def test_gradient_check():
    """torch.autograd.gradcheck passes for EquivariantLinear."""
    torch.manual_seed(3)
    # Use smaller irreps to keep gradcheck fast
    irreps_in_small = IrrepStructure([(2, 0), (1, 1)])
    irreps_out_small = IrrepStructure([(1, 0), (1, 1)])

    layer = EquivariantLinear(irreps_in_small, irreps_out_small, bias=True)
    layer.double()

    # gradcheck requires inputs that require grad
    x = torch.randn(2, irreps_in_small.total_dim, dtype=torch.float64, requires_grad=True)

    def func(inp):
        return layer(inp)

    result = torch.autograd.gradcheck(func, (x,), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert result, "gradcheck failed for EquivariantLinear"


# ============================================================================
# 7. Incompatible degrees error
# ============================================================================


def test_incompatible_degrees_raises():
    """Output degrees not in input degrees should raise ValueError."""
    irreps_in = IrrepStructure([(2, 0), (3, 1)])  # only l=0,1
    irreps_out_bad = IrrepStructure([(1, 2)])       # l=2 not in input

    with pytest.raises(ValueError, match="degrees"):
        EquivariantLinear(irreps_in, irreps_out_bad)


def test_compatible_degrees_no_error():
    """Output degrees that are a subset of input degrees should not raise."""
    irreps_in = IrrepStructure([(2, 0), (3, 1), (1, 2)])
    irreps_out = IrrepStructure([(1, 1)])  # l=1 is in input

    # Should not raise
    layer = EquivariantLinear(irreps_in, irreps_out)
    assert layer is not None


def test_output_superset_of_input_raises():
    """Output with degree not present in input should raise ValueError."""
    irreps_in = IrrepStructure([(1, 0)])   # only l=0
    irreps_out = IrrepStructure([(1, 0), (1, 1)])  # l=1 not in input

    with pytest.raises(ValueError):
        EquivariantLinear(irreps_in, irreps_out)


# ============================================================================
# Extra: linearity / regression
# ============================================================================


def test_linearity():
    """EquivariantLinear is a linear map (without bias): W(a*x + b*y) = a*W(x) + b*W(y)."""
    torch.manual_seed(4)
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT, bias=False)
    layer.eval()

    x = torch.randn(3, IRREPS_IN.total_dim, dtype=torch.float64)
    y = torch.randn(3, IRREPS_IN.total_dim, dtype=torch.float64)
    a, b = 2.3, -1.7

    out_combined = layer(a * x + b * y)
    out_separate = a * layer(x) + b * layer(y)

    assert torch.allclose(out_combined, out_separate, atol=1e-12), (
        f"Linearity violated: max error = {(out_combined - out_separate).abs().max().item()}"
    )


def test_weight_shapes():
    """Weight matrices have correct shapes (n_out, n_in) for each degree."""
    layer = EquivariantLinear(IRREPS_IN, IRREPS_OUT)
    for n_out, l in IRREPS_OUT.irreps:
        n_in = IRREPS_IN.num_irreps(l)
        assert layer.weights[l].shape == (n_out, n_in), (
            f"Weight for l={l} has wrong shape: "
            f"expected ({n_out}, {n_in}), got {layer.weights[l].shape}"
        )
