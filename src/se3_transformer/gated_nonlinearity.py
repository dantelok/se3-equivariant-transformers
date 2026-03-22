"""Equivariant nonlinearities for steerable features.

Implements norm-based and gated activation functions that respect
SO(3) equivariance constraints on irreducible representation features.

Tensor layout conventions:
- Degree-first ordering: all n_l copies of degree l are contiguous
- m-ordering: -l to +l ascending
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from se3_transformer.utils import IrrepStructure

_ACTIVATIONS = {
    "silu": nn.SiLU(),
    "gelu": nn.GELU(),
    "relu": nn.ReLU(),
    "sigmoid": nn.Sigmoid(),
    "tanh": nn.Tanh(),
}


class GatedNonlinearity(nn.Module):
    """Equivariant nonlinearity for steerable features.

    Two modes:
        'norm': Norm-based activation. Scalar (l=0) features get a pointwise
            activation. Higher-order (l>0) features are gated by a smooth
            function of their norm: sigma(||f||) * f / (||f|| + eps).
        'gate': Gated nonlinearity. The input contains extra gate scalars
            (one per l>0 channel). Scalar features get a pointwise activation.
            Higher-order features are multiplied by sigmoid(gate_scalar).
            Gate scalars are consumed and not present in the output.
    """

    def __init__(
        self,
        irreps: IrrepStructure,
        mode: str = "gate",
        activation: str = "silu",
        gate_activation: str = "sigmoid",
        eps: float = 1e-8,
    ):
        """
        Args:
            irreps: The OUTPUT irrep structure (without gate scalars).
                    For gate mode, the expected INPUT structure is irreps.with_gates().
            mode: 'norm' or 'gate'
            activation: Activation for l=0 features ('silu', 'gelu', 'relu')
            gate_activation: Activation for gate scalars in gate mode ('sigmoid', 'tanh')
            eps: Epsilon for numerical stability in norm mode
        """
        super().__init__()
        if mode not in ("norm", "gate"):
            raise ValueError(f"mode must be 'norm' or 'gate', got '{mode}'")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}', choose from {list(_ACTIVATIONS)}")
        if gate_activation not in _ACTIVATIONS:
            raise ValueError(f"Unknown gate_activation '{gate_activation}', choose from {list(_ACTIVATIONS)}")

        self.irreps = irreps
        self.mode = mode
        self.activation = _ACTIVATIONS[activation]
        self.gate_activation = _ACTIVATIONS[gate_activation]
        self.eps = eps

    @property
    def input_irreps(self) -> IrrepStructure:
        """The expected input IrrepStructure."""
        if self.mode == "gate":
            return self.irreps.with_gates()
        return self.irreps

    def forward(self, x: Tensor) -> Tensor:
        """Apply equivariant nonlinearity.

        Args:
            x: Input tensor of shape (batch, input_dim) where input_dim is
               irreps.total_dim for norm mode or irreps.with_gates().total_dim
               for gate mode.

        Returns:
            Output tensor of shape (batch, irreps.total_dim).
        """
        if self.mode == "norm":
            return self._forward_norm(x)
        return self._forward_gate(x)

    def _forward_norm(self, x: Tensor) -> Tensor:
        """Norm-based activation."""
        parts = []
        for n, l in self.irreps.irreps:
            s = self.irreps.slice(l)
            block = x[:, s]  # (batch, n * (2l+1))
            if l == 0:
                parts.append(self.activation(block))
            else:
                dim = 2 * l + 1
                # (batch, n, 2l+1)
                block = block.view(x.shape[0], n, dim)
                # Norm per channel: (batch, n)
                norm = torch.linalg.norm(block, dim=-1, keepdim=True)
                # sigma(||f||) * f / (||f|| + eps)
                gate = self.activation(norm) / (norm + self.eps)
                parts.append((gate * block).reshape(x.shape[0], -1))
        return torch.cat(parts, dim=-1)

    def _forward_gate(self, x: Tensor) -> Tensor:
        """Gated nonlinearity."""
        input_irreps = self.irreps.with_gates()
        n_orig_scalars = self.irreps.num_irreps(0)
        n_gates = self.irreps.n_gate_scalars

        parts = []

        # Extract the l=0 block from the input (original scalars + gate scalars)
        l0_slice = input_irreps.slice(0)
        l0_block = x[:, l0_slice]  # (batch, n_orig_scalars + n_gates)

        # Original scalars get pointwise activation
        orig_scalars = l0_block[:, :n_orig_scalars]
        if n_orig_scalars > 0:
            parts.append(self.activation(orig_scalars))

        # Gate scalars
        gate_scalars = l0_block[:, n_orig_scalars : n_orig_scalars + n_gates]
        gate_values = self.gate_activation(gate_scalars)  # (batch, n_gates)

        # Apply gates to l>0 features
        gate_idx = 0
        for n, l in self.irreps.irreps:
            if l == 0:
                continue
            s = input_irreps.slice(l)
            block = x[:, s]  # (batch, n * (2l+1))
            dim = 2 * l + 1
            block = block.view(x.shape[0], n, dim)
            # Each of the n channels gets one gate scalar
            channel_gates = gate_values[:, gate_idx : gate_idx + n]  # (batch, n)
            block = channel_gates.unsqueeze(-1) * block  # (batch, n, 2l+1)
            parts.append(block.reshape(x.shape[0], -1))
            gate_idx += n

        return torch.cat(parts, dim=-1)

    def extra_repr(self) -> str:
        return f"irreps={self.irreps}, mode='{self.mode}'"
