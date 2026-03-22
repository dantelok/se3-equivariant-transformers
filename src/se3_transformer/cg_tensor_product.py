"""Learnable Clebsch-Gordan tensor product for SO(3)-equivariant neural networks.

Couples two steerable features via CG coefficients with learnable path weights:

    output^{l_out}_{n_out, m} = sum_{l1,l2 paths} w_{l1,l2,l_out}[n_out, n1, n2]
        * sum_{m1,m2} C^{l1,m1; l2,m2}_{l_out,m} * x1^{l1}_{n1,m1} * x2^{l2}_{n2,m2}

Conventions:
- Condon-Shortley phase convention
- m-ordering: -l to +l (ascending)
- Tensor layout: degree-first (all copies of degree l contiguous)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from se3_transformer.cg_coefficients import clebsch_gordan
from se3_transformer.utils import IrrepStructure


class CGTensorProduct(nn.Module):
    """Learnable Clebsch-Gordan tensor product coupling two steerable features.

    For each valid coupling path (l1, l2) -> l_out satisfying the triangle
    inequality |l1-l2| <= l_out <= l1+l2, a learnable weight tensor of shape
    (n_out, n_in1, n_in2) scales the CG-contracted bilinear product of the
    two input features.
    """

    def __init__(
        self,
        irreps_in1: IrrepStructure,
        irreps_in2: IrrepStructure,
        irreps_out: IrrepStructure,
        path_selection: Union[str, List[Tuple[int, int, int]]] = "full",
    ):
        """
        Args:
            irreps_in1: First input irrep structure.
            irreps_in2: Second input irrep structure.
            irreps_out: Output irrep structure.
            path_selection: 'full' (all valid couplings) or a list of
                (l1, l2, l_out) tuples specifying which paths to include.
        """
        super().__init__()
        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = irreps_out

        # Enumerate valid coupling paths
        paths: List[Tuple[int, int, int]] = []
        for _n_out, l_out in irreps_out.irreps:
            for _n1, l1 in irreps_in1.irreps:
                for _n2, l2 in irreps_in2.irreps:
                    if abs(l1 - l2) <= l_out <= l1 + l2:
                        paths.append((l1, l2, l_out))

        # Filter paths if a specific selection is provided
        if path_selection != "full":
            allowed = set(path_selection)
            paths = [p for p in paths if p in allowed]

        self._paths = paths

        # Group paths by output degree for efficient forward pass
        self._paths_by_lout: Dict[int, List[Tuple[int, int]]] = {}
        for l1, l2, l_out in paths:
            self._paths_by_lout.setdefault(l_out, []).append((l1, l2))

        # Create learnable weight parameters and register CG coefficient buffers
        self._weight_keys: Dict[Tuple[int, int, int], str] = {}
        for l1, l2, l_out in paths:
            n_out = irreps_out.num_irreps(l_out)
            n_in1 = irreps_in1.num_irreps(l1)
            n_in2 = irreps_in2.num_irreps(l2)

            # Learnable path weight
            w_name = f"weight_{l1}_{l2}_{l_out}"
            w = nn.Parameter(torch.empty(n_out, n_in1, n_in2))
            self.register_parameter(w_name, w)
            self._weight_keys[(l1, l2, l_out)] = w_name

            # Fixed CG coefficients as buffer
            buf_name = f"cg_{l1}_{l2}_{l_out}"
            cg = clebsch_gordan(l1, l2, l_out)  # (2*l1+1, 2*l2+1, 2*l_out+1)
            self.register_buffer(buf_name, cg)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize path weights with Xavier uniform."""
        for l1, l2, l_out in self._paths:
            w_name = self._weight_keys[(l1, l2, l_out)]
            w = getattr(self, w_name)
            nn.init.xavier_uniform_(w)

    @property
    def num_paths(self) -> int:
        """Number of coupling paths in this tensor product."""
        return len(self._paths)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Compute the learnable CG tensor product of two steerable features.

        Args:
            x1: First input features of shape (batch, irreps_in1.total_dim).
            x2: Second input features of shape (batch, irreps_in2.total_dim).

        Returns:
            Output features of shape (batch, irreps_out.total_dim).
        """
        # Unpack inputs: {l: (batch, n_l, 2l+1)}
        feats1 = self.irreps_in1.unpack_features(x1)
        feats2 = self.irreps_in2.unpack_features(x2)

        batch = x1.shape[0]
        output: Dict[int, Tensor] = {}

        for n_out, l_out in self.irreps_out.irreps:
            dim_out = 2 * l_out + 1
            accum = x1.new_zeros(batch, n_out, dim_out)

            path_pairs = self._paths_by_lout.get(l_out, [])
            for l1, l2 in path_pairs:
                w_name = self._weight_keys[(l1, l2, l_out)]
                w = getattr(self, w_name)  # (n_out, n_in1, n_in2)
                buf_name = f"cg_{l1}_{l2}_{l_out}"
                cg = getattr(self, buf_name)  # (2*l1+1, 2*l2+1, 2*l_out+1)
                cg = cg.to(x1.dtype)

                f1 = feats1[l1]  # (batch, n_in1, 2*l1+1)
                f2 = feats2[l2]  # (batch, n_in2, 2*l2+1)

                # Step 1: Contract CG with input features over m1, m2
                # einsum: b i a, b j c, a c m -> b i j m
                # For efficiency, first contract x2 with CG over m2:
                #   t[b, i, c, m] = sum_a cg[a, c, m] * f1[b, i, a]
                #   -> einsum "acm, bia -> bicm"
                t = torch.einsum("acm,bia->bicm", cg, f1)
                # Then contract with f2 over m2 dimension (c):
                #   u[b, i, j, m] = sum_c t[b, i, c, m] * f2[b, j, c]
                #   -> einsum "bicm, bjc -> bijm"
                u = torch.einsum("bicm,bjc->bijm", t, f2)

                # Step 2: Apply learnable weights over multiplicity dimensions
                # w: (n_out, n_in1, n_in2), u: (batch, n_in1, n_in2, 2*l_out+1)
                # -> (batch, n_out, 2*l_out+1)
                contrib = torch.einsum("oij,bijm->bom", w, u)

                accum = accum + contrib

            output[l_out] = accum

        return self.irreps_out.pack_features(output)

    def extra_repr(self) -> str:
        return (
            f"irreps_in1={self.irreps_in1}, irreps_in2={self.irreps_in2}, "
            f"irreps_out={self.irreps_out}, num_paths={self.num_paths}"
        )
