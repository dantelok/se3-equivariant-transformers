"""Block-diagonal SO(3)-equivariant linear layer per Schur's lemma.

By Schur's lemma, an SO(3)-equivariant linear map between steerable features
is block-diagonal in the degree index l. For each degree l present in both
input and output, there is a learnable weight matrix W_l of shape (n'_l, n_l)
that acts on the multiplicity dimension, applied identically to each of the
(2l+1) magnetic quantum number components.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
from torch import Tensor

from se3_transformer.utils import IrrepStructure


class EquivariantLinear(nn.Module):
    """Block-diagonal equivariant linear map between steerable feature spaces.

    For each degree l present in both input and output irrep structures,
    a learnable weight matrix W_l of shape (n'_l, n_l) maps input multiplicity
    to output multiplicity. Bias is only applied to l=0 (scalars) to preserve
    SO(3) equivariance.
    """

    def __init__(
        self,
        irreps_in: IrrepStructure,
        irreps_out: IrrepStructure,
        bias: bool = True,
    ):
        """
        Args:
            irreps_in: Input irrep structure.
            irreps_out: Output irrep structure. Output degrees must be a subset
                of input degrees.
            bias: If True, add bias to l=0 features only (bias on l>0 breaks
                equivariance).
        """
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_out = irreps_out

        # Validate that output degrees are a subset of input degrees
        irreps_in.validate_compatible(irreps_out)

        # Create weight parameters for each degree in the output
        self.weights: Dict[int, nn.Parameter] = {}
        for n_out, l in irreps_out.irreps:
            n_in = irreps_in.num_irreps(l)
            w = nn.Parameter(torch.empty(n_out, n_in))
            self.register_parameter(f"weight_{l}", w)
            self.weights[l] = w

        # Bias only for l=0 scalars
        self.use_bias = bias and irreps_out.num_irreps(0) > 0
        if self.use_bias:
            n_out_0 = irreps_out.num_irreps(0)
            self.bias_0 = nn.Parameter(torch.zeros(n_out_0))
        else:
            self.register_parameter("bias_0", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights with Kaiming uniform, bias with zeros."""
        for l, w in self.weights.items():
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        if self.use_bias:
            nn.init.zeros_(self.bias_0)

    def forward(self, x: Tensor) -> Tensor:
        """Apply block-diagonal equivariant linear map.

        Args:
            x: Input features of shape (batch, irreps_in.total_dim)

        Returns:
            Output features of shape (batch, irreps_out.total_dim)
        """
        parts: List[Tensor] = []

        for n_out, l in self.irreps_out.irreps:
            n_in = self.irreps_in.num_irreps(l)
            dim_2l1 = 2 * l + 1

            # Extract input block for degree l: (batch, n_in * (2l+1))
            s = self.irreps_in.slice(l)
            x_l = x[:, s].view(x.shape[0], n_in, dim_2l1)  # (batch, n_in, 2l+1)

            # Apply weight: (n_out, n_in) x (batch, n_in, 2l+1) -> (batch, n_out, 2l+1)
            w = self.weights[l].to(dtype=x_l.dtype)
            out_l = torch.einsum("ij,bjm->bim", w, x_l)

            # Add bias for l=0 only
            if l == 0 and self.use_bias:
                out_l = out_l + self.bias_0.to(dtype=x_l.dtype).view(1, n_out, 1)

            # Flatten back: (batch, n_out * (2l+1))
            parts.append(out_l.reshape(x.shape[0], n_out * dim_2l1))

        return torch.cat(parts, dim=-1)

    def extra_repr(self) -> str:
        return (
            f"irreps_in={self.irreps_in}, irreps_out={self.irreps_out}, "
            f"bias={self.use_bias}"
        )
