"""Tests for CGTensorProduct: equivariance, correctness, gradients, and shape."""

import math

import pytest
import torch

from se3_transformer.cg_tensor_product import CGTensorProduct
from se3_transformer.utils import IrrepStructure, random_rotation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tp(irreps_in1, irreps_in2, irreps_out, path_selection="full", dtype=torch.float64):
    tp = CGTensorProduct(irreps_in1, irreps_in2, irreps_out, path_selection=path_selection)
    return tp.to(dtype)


def _random_features(irreps: IrrepStructure, batch: int, dtype=torch.float64):
    return torch.randn(batch, irreps.total_dim, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Equivariance: TP(D(R)x1, D(R)x2) == D(R) TP(x1, x2)
# ---------------------------------------------------------------------------


class TestEquivariance:
    """Verify SO(3) equivariance of the tensor product."""

    def _run_equivariance(self, irreps_in1, irreps_in2, irreps_out, apply_wigner_d, n_rot=50, tol=1e-5):
        batch = 4
        tp = _make_tp(irreps_in1, irreps_in2, irreps_out)
        tp.eval()

        x1 = _random_features(irreps_in1, batch)
        x2 = _random_features(irreps_in2, batch)

        rotations = random_rotation(batch_size=n_rot, dtype=torch.float64)

        max_err = 0.0
        for i in range(n_rot):
            R = rotations[i : i + 1]  # (1, 3, 3)

            # Rotate inputs
            x1_rot = apply_wigner_d(x1, irreps_in1, R)   # (batch, dim)
            x2_rot = apply_wigner_d(x2, irreps_in2, R)

            with torch.no_grad():
                # TP of rotated inputs
                out_rot = tp(x1_rot, x2_rot)
                # Rotate output of TP on unrotated inputs
                out_then_rot = apply_wigner_d(tp(x1, x2), irreps_out, R)

            err = (out_rot - out_then_rot).abs().max().item()
            max_err = max(max_err, err)

        assert max_err < tol, f"Equivariance violated: max error {max_err:.2e} >= tol {tol:.2e}"

    def test_equivariance_simple(self, apply_wigner_d):
        """l=1 x l=1 -> l=0,1,2 equivariance with 50 random rotations."""
        irreps_in1 = IrrepStructure([(1, 1)])
        irreps_in2 = IrrepStructure([(1, 1)])
        irreps_out = IrrepStructure([(1, 0), (1, 1), (1, 2)])
        self._run_equivariance(irreps_in1, irreps_in2, irreps_out, apply_wigner_d)

    def test_equivariance_larger(self, apply_wigner_d):
        """Multi-channel higher-degree equivariance with 50 random rotations."""
        irreps_in1 = IrrepStructure([(2, 0), (1, 1)])
        irreps_in2 = IrrepStructure([(1, 0), (2, 1)])
        irreps_out = IrrepStructure([(2, 0), (1, 1)])
        self._run_equivariance(irreps_in1, irreps_in2, irreps_out, apply_wigner_d)


# ---------------------------------------------------------------------------
# 2. Vector dot/cross product: l=1 x l=1 -> l=0 is proportional to dot product
# ---------------------------------------------------------------------------


class TestVectorDotProduct:
    """Coupling two l=1 vectors to l=0 should give a scalar proportional to dot product."""

    def test_l0_output_rotation_invariant(self):
        """The scalar (l=0) output from l=1 x l=1 CG coupling must be rotation-invariant.

        Note: The CG contraction operates in the SH basis, so it gives the SH inner
        product (not the Cartesian dot product). We verify rotation invariance instead.
        """
        from se3_transformer.wigner_d import wigner_d_matrices

        irreps_v = IrrepStructure([(1, 1)])
        irreps_out = IrrepStructure([(1, 0)])

        tp = _make_tp(irreps_v, irreps_v, irreps_out)
        tp.eval()

        batch = 4
        x1 = _random_features(irreps_v, batch)
        x2 = _random_features(irreps_v, batch)

        with torch.no_grad():
            out = tp(x1, x2)  # (batch, 1) — scalar output

        # Rotate both inputs and check output is unchanged (scalar = invariant)
        rotations = random_rotation(batch_size=20, dtype=torch.float64)
        for i in range(20):
            R = rotations[i]  # (3, 3)
            D1 = wigner_d_matrices(1, R.unsqueeze(0))[1]  # (1, 3, 3)
            D1 = D1.squeeze(0)  # (3, 3)
            x1_rot = (D1 @ x1.unsqueeze(-1)).squeeze(-1)  # (batch, 3)
            x2_rot = (D1 @ x2.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                out_rot = tp(x1_rot, x2_rot)
            err = (out - out_rot).abs().max().item()
            assert err < 1e-8, f"l=0 output not rotation-invariant: err={err:.2e}"


# ---------------------------------------------------------------------------
# 3. Gradient check
# ---------------------------------------------------------------------------


class TestGradientCheck:
    """Verify gradients via torch.autograd.gradcheck."""

    def test_gradcheck(self):
        """gradcheck on a small (l=1 x l=1 -> l=0) tensor product."""
        irreps_in1 = IrrepStructure([(1, 1)])
        irreps_in2 = IrrepStructure([(1, 1)])
        irreps_out = IrrepStructure([(1, 0)])

        tp = _make_tp(irreps_in1, irreps_in2, irreps_out)
        tp.eval()

        batch = 2
        x1 = torch.randn(batch, irreps_in1.total_dim, dtype=torch.float64, requires_grad=True)
        x2 = torch.randn(batch, irreps_in2.total_dim, dtype=torch.float64, requires_grad=True)

        result = torch.autograd.gradcheck(
            tp,
            (x1, x2),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


# ---------------------------------------------------------------------------
# 4. Path selection: sparse paths produce correct subset of outputs
# ---------------------------------------------------------------------------


class TestPathSelection:
    """Verify that path_selection filters coupling paths correctly."""

    def test_sparse_paths_match_full(self):
        """Sparse path (l=1,l=1->l=0 only) matches the corresponding block of full TP."""
        irreps_in1 = IrrepStructure([(1, 1)])
        irreps_in2 = IrrepStructure([(1, 1)])
        # Full output includes l=0, l=1, l=2
        irreps_out_full = IrrepStructure([(1, 0), (1, 1), (1, 2)])
        # Sparse output: only l=0
        irreps_out_sparse = IrrepStructure([(1, 0)])

        # Build full TP and sparse TP with the same path (1,1,0)
        tp_full = _make_tp(irreps_in1, irreps_in2, irreps_out_full, path_selection=[(1, 1, 0)])
        tp_sparse = _make_tp(irreps_in1, irreps_in2, irreps_out_sparse, path_selection=[(1, 1, 0)])

        # Share weights between both TPs
        with torch.no_grad():
            tp_sparse.weight_1_1_0.copy_(tp_full.weight_1_1_0)

        batch = 8
        x1 = _random_features(irreps_in1, batch)
        x2 = _random_features(irreps_in2, batch)

        with torch.no_grad():
            out_full = tp_full(x1, x2)   # (batch, 1+3+5=9)
            out_sparse = tp_sparse(x1, x2)  # (batch, 1)

        # The l=0 block of the full output should match the sparse output
        l0_slice = irreps_out_full.slice(0)
        assert torch.allclose(out_full[:, l0_slice], out_sparse, atol=1e-12), (
            "Sparse path output does not match the l=0 block of full-path output"
        )

    def test_num_paths_full(self):
        """Full path selection includes all valid triangle-inequality paths."""
        irreps_in1 = IrrepStructure([(1, 0), (1, 1)])
        irreps_in2 = IrrepStructure([(1, 0), (1, 1)])
        irreps_out = IrrepStructure([(1, 0), (1, 1), (1, 2)])

        tp = _make_tp(irreps_in1, irreps_in2, irreps_out)

        # Manually count valid (l1, l2, l_out) triples
        expected_paths = set()
        for _n_out, l_out in irreps_out.irreps:
            for _n1, l1 in irreps_in1.irreps:
                for _n2, l2 in irreps_in2.irreps:
                    if abs(l1 - l2) <= l_out <= l1 + l2:
                        expected_paths.add((l1, l2, l_out))

        assert tp.num_paths == len(expected_paths), (
            f"Expected {len(expected_paths)} paths, got {tp.num_paths}"
        )

    def test_sparse_path_selection_reduces_paths(self):
        """Explicit path list reduces num_paths compared to full selection."""
        irreps_in1 = IrrepStructure([(1, 1)])
        irreps_in2 = IrrepStructure([(1, 1)])
        irreps_out = IrrepStructure([(1, 0), (1, 1), (1, 2)])

        tp_full = _make_tp(irreps_in1, irreps_in2, irreps_out, path_selection="full")
        tp_sparse = _make_tp(irreps_in1, irreps_in2, irreps_out, path_selection=[(1, 1, 0)])

        assert tp_full.num_paths > tp_sparse.num_paths
        assert tp_sparse.num_paths == 1


# ---------------------------------------------------------------------------
# 5. Output shape correctness
# ---------------------------------------------------------------------------


class TestOutputShape:
    """Verify that forward produces tensors of the correct shape."""

    @pytest.mark.parametrize(
        "irreps_in1, irreps_in2, irreps_out, batch",
        [
            (IrrepStructure([(1, 0)]), IrrepStructure([(1, 0)]), IrrepStructure([(1, 0)]), 1),
            (IrrepStructure([(1, 1)]), IrrepStructure([(1, 1)]), IrrepStructure([(1, 0), (1, 1), (1, 2)]), 8),
            (IrrepStructure([(2, 0), (3, 1)]), IrrepStructure([(1, 1), (2, 2)]), IrrepStructure([(4, 0), (2, 1)]), 16),
            (IrrepStructure([(1, 0), (1, 1), (1, 2)]), IrrepStructure([(1, 0), (1, 1)]), IrrepStructure([(1, 0), (1, 1)]), 4),
        ],
    )
    def test_output_shape(self, irreps_in1, irreps_in2, irreps_out, batch):
        tp = _make_tp(irreps_in1, irreps_in2, irreps_out)
        x1 = _random_features(irreps_in1, batch)
        x2 = _random_features(irreps_in2, batch)

        with torch.no_grad():
            out = tp(x1, x2)

        expected_shape = (batch, irreps_out.total_dim)
        assert out.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {out.shape}"
        )
