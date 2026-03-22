"""Shared test fixtures for SE(3)-equivariant primitives test suite."""

import pytest
import torch

from se3_transformer.utils import IrrepStructure, random_rotation


@pytest.fixture
def equivariance_tolerance():
    """Tolerance for equivariance checks (float64)."""
    return 1e-10


@pytest.fixture
def analytical_tolerance():
    """Tolerance for comparison against known analytical values."""
    return 1e-12


@pytest.fixture
def random_rotation_batch():
    """Generate batch of 100 uniform random SO(3) rotations for equivariance tests."""
    return random_rotation(batch_size=100, dtype=torch.float64)


@pytest.fixture
def random_steerable_features():
    """Factory fixture: generate random features with given IrrepStructure."""

    def _make(irreps: IrrepStructure, batch_size: int = 10, dtype=torch.float64):
        return torch.randn(batch_size, irreps.total_dim, dtype=dtype)

    return _make


@pytest.fixture
def apply_wigner_d():
    """Factory fixture: apply Wigner D rotation to steerable features.

    Applies D^(l)(R) to each degree-l block of the feature tensor.
    """
    from se3_transformer.wigner_d import wigner_d_matrices

    def _apply(features: torch.Tensor, irreps: IrrepStructure, rotations: torch.Tensor):
        """
        Args:
            features: (batch, total_dim) steerable features
            irreps: IrrepStructure describing the feature layout
            rotations: (batch, 3, 3) rotation matrices
        """
        batch = features.shape[0]
        n_rot = rotations.shape[0]

        # Handle broadcasting: if batch != n_rot, expand
        if batch == 1 and n_rot > 1:
            features = features.expand(n_rot, -1)
            batch = n_rot
        elif n_rot == 1 and batch > 1:
            rotations = rotations.expand(batch, -1, -1)

        D_mats = wigner_d_matrices(irreps.l_max, rotations)

        unpacked = irreps.unpack_features(features)
        rotated = {}
        for l, feat in unpacked.items():
            # feat: (batch, n_l, 2l+1)
            # D_mats[l]: (batch, 2l+1, 2l+1)
            D = D_mats[l]  # (batch, 2l+1, 2l+1)
            # D is a homomorphism. To rotate features (equivariant action), use D directly.
            # Note: Y(R^{-1}n) = D(R)^T Y(n), but feature rotation is D(R) @ feature.
            rotated[l] = torch.einsum("bij,bnj->bni", D, feat)

        return irreps.pack_features(rotated)

    return _apply
