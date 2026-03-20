"""
Rotation utilities and IrrepStructure for SO(3)-equivariant primitives.

Conventions:
- Condon-Shortley phase convention throughout
- m-ordering: -l to +l (ascending)
- Tensor layout: degree-first (all copies of degree l contiguous)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


# ============================================================================
# IrrepStructure
# ============================================================================


@dataclass(frozen=True)
class IrrepStructure:
    """Represents the irreducible representation structure of a steerable feature.

    Specified as a list of (multiplicity, degree) pairs, e.g.:
        IrrepStructure([(2, 0), (3, 1), (1, 2)])
    means 2 copies of l=0 (scalars), 3 copies of l=1 (vectors), 1 copy of l=2.

    Tensor layout (degree-first):
        [n_0 copies of 1-dim | n_1 copies of 3-dim | n_2 copies of 5-dim | ...]
        Each degree-l block has shape (n_l, 2l+1) when unpacked.
    """

    irreps: Tuple[Tuple[int, int], ...]  # ((multiplicity, degree), ...)

    def __init__(self, irreps: List[Tuple[int, int]] | Tuple[Tuple[int, int], ...]):
        # Sort by degree and convert to tuple for immutability
        sorted_irreps = tuple(sorted(irreps, key=lambda x: x[1]))
        # Validate no duplicate degrees
        degrees = [l for _, l in sorted_irreps]
        if len(degrees) != len(set(degrees)):
            raise ValueError(f"Duplicate degrees in irreps: {sorted_irreps}")
        for n, l in sorted_irreps:
            if n < 0:
                raise ValueError(f"Multiplicity must be non-negative, got {n} for l={l}")
            if l < 0:
                raise ValueError(f"Degree must be non-negative, got l={l}")
        object.__setattr__(self, "irreps", sorted_irreps)

    @property
    def total_dim(self) -> int:
        """Total dimension of the flat feature tensor."""
        return sum(n * (2 * l + 1) for n, l in self.irreps)

    @property
    def l_max(self) -> int:
        """Maximum degree."""
        if not self.irreps:
            return -1
        return max(l for _, l in self.irreps)

    def num_irreps(self, l: int) -> int:
        """Number of copies (multiplicity) of degree l."""
        for n, deg in self.irreps:
            if deg == l:
                return n
        return 0

    def dim(self, l: int) -> int:
        """Total dimension for degree l: n_l * (2l+1)."""
        return self.num_irreps(l) * (2 * l + 1)

    def slice(self, l: int) -> slice:
        """Return the slice into the flat tensor for all features of degree l."""
        offset = 0
        for n, deg in self.irreps:
            if deg == l:
                return slice(offset, offset + n * (2 * l + 1))
            offset += n * (2 * deg + 1)
        raise ValueError(f"Degree l={l} not in this IrrepStructure")

    def _degree_offset(self, l: int) -> int:
        """Starting index of degree l in the flat tensor."""
        offset = 0
        for n, deg in self.irreps:
            if deg == l:
                return offset
            offset += n * (2 * deg + 1)
        raise ValueError(f"Degree l={l} not in this IrrepStructure")

    @property
    def degrees(self) -> List[int]:
        """List of degrees present."""
        return [l for _, l in self.irreps]

    def __add__(self, other: IrrepStructure) -> IrrepStructure:
        """Concatenate two IrrepStructures (add multiplicities for shared degrees)."""
        combined: Dict[int, int] = {}
        for n, l in self.irreps:
            combined[l] = combined.get(l, 0) + n
        for n, l in other.irreps:
            combined[l] = combined.get(l, 0) + n
        return IrrepStructure([(n, l) for l, n in sorted(combined.items())])

    def with_gates(self) -> IrrepStructure:
        """Return augmented IrrepStructure with extra scalar gates for GatedNonlinearity.

        Adds one scalar gate per non-scalar channel (i.e., per copy of l>0).
        """
        n_gates = sum(n for n, l in self.irreps if l > 0)
        if n_gates == 0:
            return self
        # Add gate scalars to existing l=0 count
        existing_scalars = self.num_irreps(0)
        new_irreps = [(existing_scalars + n_gates, 0)]
        for n, l in self.irreps:
            if l > 0:
                new_irreps.append((n, l))
        return IrrepStructure(new_irreps)

    @property
    def n_gate_scalars(self) -> int:
        """Number of gate scalars needed (one per non-scalar channel)."""
        return sum(n for n, l in self.irreps if l > 0)

    def validate_compatible(self, other: IrrepStructure) -> None:
        """Check that other's degrees are a subset of self's degrees.

        For EquivariantLinear: output l-values must be a subset of input l-values
        (cannot create angular momentum from nothing in a linear map).
        """
        self_degrees = set(self.degrees)
        other_degrees = set(other.degrees)
        if not other_degrees.issubset(self_degrees):
            extra = other_degrees - self_degrees
            raise ValueError(
                f"Output degrees {extra} not present in input. "
                f"Input has {self_degrees}, output wants {other_degrees}."
            )

    def unpack_features(self, flat: Tensor) -> Dict[int, Tensor]:
        """Unpack flat tensor into dict of {degree: tensor of shape (batch, n_l, 2l+1)}.

        Args:
            flat: Tensor of shape (batch, total_dim) or (total_dim,)
        """
        squeeze = flat.dim() == 1
        if squeeze:
            flat = flat.unsqueeze(0)
        result = {}
        for n, l in self.irreps:
            s = self.slice(l)
            chunk = flat[:, s]  # (batch, n_l * (2l+1))
            result[l] = chunk.view(flat.shape[0], n, 2 * l + 1)
        if squeeze:
            result = {l: v.squeeze(0) for l, v in result.items()}
        return result

    def pack_features(self, features: Dict[int, Tensor]) -> Tensor:
        """Pack dict of {degree: tensor} into flat tensor.

        Args:
            features: Dict mapping degree l to tensor of shape (batch, n_l, 2l+1)
        """
        parts = []
        for n, l in self.irreps:
            if l not in features:
                raise ValueError(f"Missing degree l={l} in features dict")
            t = features[l]
            if t.dim() == 2:
                t = t.unsqueeze(0)
            parts.append(t.reshape(t.shape[0], -1))  # (batch, n_l * (2l+1))
        return torch.cat(parts, dim=-1)

    def __repr__(self) -> str:
        parts = [f"{n}x{l}" for n, l in self.irreps]
        return f"IrrepStructure({' + '.join(parts)})"


# ============================================================================
# Rotation Utilities
# ============================================================================


def quaternion_to_matrix(q: Tensor) -> Tensor:
    """Convert unit quaternions to rotation matrices.

    Args:
        q: Quaternions (w, x, y, z) of shape (..., 4)

    Returns:
        Rotation matrices of shape (..., 3, 3)
    """
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)

    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.unflatten(-1, (3, 3))


def matrix_to_quaternion(R: Tensor) -> Tensor:
    """Convert rotation matrices to unit quaternions (w, x, y, z).

    Uses Shepperd's method for numerical stability.

    Args:
        R: Rotation matrices of shape (..., 3, 3)

    Returns:
        Quaternions (w, x, y, z) of shape (..., 4)
    """
    batch_shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    q = torch.zeros(R.shape[0], 4, device=R.device, dtype=R.dtype)

    # Case 1: trace > 0
    mask1 = trace > 0
    if mask1.any():
        s = torch.sqrt(trace[mask1] + 1.0) * 2  # s = 4*w
        q[mask1, 0] = 0.25 * s
        q[mask1, 1] = (R[mask1, 2, 1] - R[mask1, 1, 2]) / s
        q[mask1, 2] = (R[mask1, 0, 2] - R[mask1, 2, 0]) / s
        q[mask1, 3] = (R[mask1, 1, 0] - R[mask1, 0, 1]) / s

    # Case 2: R[0,0] is largest diagonal
    mask2 = (~mask1) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    if mask2.any():
        s = torch.sqrt(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2]) * 2
        q[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s
        q[mask2, 1] = 0.25 * s
        q[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s
        q[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s

    # Case 3: R[1,1] is largest diagonal
    mask3 = (~mask1) & (~mask2) & (R[:, 1, 1] > R[:, 2, 2])
    if mask3.any():
        s = torch.sqrt(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2]) * 2
        q[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s
        q[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s
        q[mask3, 2] = 0.25 * s
        q[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s

    # Case 4: R[2,2] is largest diagonal
    mask4 = (~mask1) & (~mask2) & (~mask3)
    if mask4.any():
        s = torch.sqrt(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1]) * 2
        q[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s
        q[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s
        q[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s
        q[mask4, 3] = 0.25 * s

    # Ensure w > 0 for canonical form
    q = q * torch.sign(q[:, 0:1]).clamp(min=0).add(0.5).sign()

    return F.normalize(q, dim=-1).reshape(*batch_shape, 4)


def axis_angle_to_matrix(axis_angle: Tensor) -> Tensor:
    """Convert axis-angle vectors to rotation matrices via Rodrigues' formula.

    Args:
        axis_angle: Axis-angle vectors of shape (..., 3).
            Direction is the rotation axis, magnitude is the angle in radians.

    Returns:
        Rotation matrices of shape (..., 3, 3)
    """
    theta = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)  # (..., 1)
    # Avoid division by zero for small angles
    safe_theta = theta.clamp(min=1e-8)
    axis = axis_angle / safe_theta  # (..., 3)

    # Skew-symmetric matrix K
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    K = torch.stack(
        [zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=-1
    ).unflatten(-1, (3, 3))

    theta_sq = theta.unsqueeze(-1)  # (..., 1, 1)
    I = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).expand_as(K)

    # Rodrigues: R = I + sin(theta)*K + (1-cos(theta))*K^2
    R = I + torch.sin(theta_sq) * K + (1 - torch.cos(theta_sq)) * (K @ K)

    # For very small angles, R ≈ I + theta*K (first-order Taylor)
    small = (theta < 1e-6).squeeze(-1)
    if small.any():
        R[small] = I[small] + theta_sq[small] * K[small]

    return R


def euler_to_matrix(alpha: Tensor, beta: Tensor, gamma: Tensor) -> Tensor:
    """Convert ZYZ Euler angles to rotation matrices.

    R = Rz(alpha) @ Ry(beta) @ Rz(gamma)

    Args:
        alpha, beta, gamma: Euler angles, each of shape (...)

    Returns:
        Rotation matrices of shape (..., 3, 3)
    """
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    cb, sb = torch.cos(beta), torch.sin(beta)
    cg, sg = torch.cos(gamma), torch.sin(gamma)

    # R = Rz(alpha) @ Ry(beta) @ Rz(gamma), ZYZ convention
    R = torch.stack(
        [
            ca * cb * cg - sa * sg,
            -ca * cb * sg - sa * cg,
            ca * sb,
            sa * cb * cg + ca * sg,
            -sa * cb * sg + ca * cg,
            sa * sb,
            -sb * cg,
            sb * sg,
            cb,
        ],
        dim=-1,
    )
    return R.unflatten(-1, (3, 3))


def matrix_to_euler(R: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Convert rotation matrices to ZYZ Euler angles.

    Args:
        R: Rotation matrices of shape (..., 3, 3)

    Returns:
        (alpha, beta, gamma) each of shape (...)
    """
    # beta = arccos(R[2,2]), handling numerical edge cases
    beta = torch.acos(R[..., 2, 2].clamp(-1 + 1e-7, 1 - 1e-7))

    # Handle gimbal lock: beta ≈ 0 or beta ≈ pi
    safe_sb = torch.sin(beta).clamp(min=1e-7)

    alpha = torch.atan2(R[..., 1, 2] / safe_sb, R[..., 0, 2] / safe_sb)
    gamma = torch.atan2(R[..., 2, 1] / safe_sb, -R[..., 2, 0] / safe_sb)

    # At gimbal lock (beta ≈ 0): alpha + gamma = atan2(R[1,0], R[0,0])
    gimbal = torch.sin(beta).abs() < 1e-6
    if gimbal.any():
        alpha_plus_gamma = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        alpha = torch.where(gimbal, alpha_plus_gamma, alpha)
        gamma = torch.where(gimbal, torch.zeros_like(gamma), gamma)

    return alpha, beta, gamma


def random_rotation(batch_size: int = 1, device: str = "cpu", dtype: torch.dtype = torch.float64) -> Tensor:
    """Sample uniform random SO(3) rotations via random quaternions.

    Args:
        batch_size: Number of rotations to generate
        device: Device for the output tensor
        dtype: Data type for the output tensor

    Returns:
        Rotation matrices of shape (batch_size, 3, 3)
    """
    # Sample uniform random quaternions on S^3
    q = torch.randn(batch_size, 4, device=device, dtype=dtype)
    q = F.normalize(q, dim=-1)
    # Ensure w > 0 for canonical form
    q = q * torch.sign(q[:, 0:1]).clamp(min=0).add(0.5).sign()
    return quaternion_to_matrix(q)
