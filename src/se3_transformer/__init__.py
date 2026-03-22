"""SE(3)-Equivariant Transformer Primitives.

A pure PyTorch library of SO(3)-equivariant neural network building blocks
supporting arbitrary maximum spherical harmonic degree L.

Conventions:
- Condon-Shortley phase convention throughout
- m-ordering: -l to +l (ascending)
- Tensor layout: degree-first (all copies of degree l contiguous)

Modules:
    SphericalHarmonics: Real spherical harmonics Y_l^m evaluation
    WignerD: Wigner D-matrices D^(l)(R) via Euler-angle decomposition
    CGTensorProduct: Learnable Clebsch-Gordan tensor product
    EquivariantLinear: Block-diagonal equivariant linear layer
    GatedNonlinearity: Norm-based and gated equivariant nonlinearities
"""

from se3_transformer.cg_coefficients import clebsch_gordan, cg_matrix, clear_cg_cache
from se3_transformer.cg_tensor_product import CGTensorProduct
from se3_transformer.equivariant_linear import EquivariantLinear
from se3_transformer.gated_nonlinearity import GatedNonlinearity
from se3_transformer.spherical_harmonics import (
    SphericalHarmonics,
    spherical_harmonics,
    associated_legendre,
)
from se3_transformer.utils import IrrepStructure, random_rotation
from se3_transformer.wigner_d import WignerD, wigner_d_matrix, wigner_d_matrices

__all__ = [
    "IrrepStructure",
    "SphericalHarmonics",
    "spherical_harmonics",
    "associated_legendre",
    "WignerD",
    "wigner_d_matrix",
    "wigner_d_matrices",
    "clebsch_gordan",
    "cg_matrix",
    "clear_cg_cache",
    "CGTensorProduct",
    "EquivariantLinear",
    "GatedNonlinearity",
    "random_rotation",
]
