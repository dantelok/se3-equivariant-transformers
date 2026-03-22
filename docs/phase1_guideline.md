# Phase 1 Guideline: SE(3)-Equivariant Primitives Library

## Overview

Phase 1 has built the foundational SO(3)-equivariant neural network primitives in pure PyTorch. These five modules—**SphericalHarmonics**, **WignerD**, **CGTensorProduct**, **EquivariantLinear**, and **GatedNonlinearity**—provide the mathematical building blocks for equivariant transformers. Together with **IrrepStructure**, they implement the rigorous conventions needed for provably equivariant computations.

The library supports arbitrary maximum spherical harmonic degree (L_max), with no dependency on e3nn. Every module respects SO(3) equivariance: rotating input features by D(R) rotates the output by the same D(R), preserving geometric structure automatically. This is the core advantage over standard neural networks, which must learn equivariance from data.

All code uses **float64 internally for mathematical precision**, casting to user dtype only at module boundaries. This prevents accumulation of rounding errors in sensitive operations like Clebsch-Gordan recurrence and Wigner small-d computation.

---

## Conventions

These conventions are **mandatory** throughout the library. Violating any of them will introduce silent bugs that break equivariance.

### Condon-Shortley Phase

All modules use the **Condon-Shortley phase convention** for associated Legendre polynomials and spherical harmonics. This includes the (-1)^m factor in P_l^m(x). This is standard in physics (Sakurai, Varshalovich) and in e3nn. It must be consistent across SphericalHarmonics, WignerD, and CGTensorProduct, or equivariance will fail silently.

### m-Ordering

Within each degree-l block, the magnetic quantum number m runs **-l to +l in ascending order**:

```
m = -l, -l+1, ..., -1, 0, 1, ..., l-1, l
```

This applies to all tensors: spherical harmonics output, Wigner D-matrix rows/columns, CG coefficient indices, and feature blocks.

### Degree-First Tensor Layout

Flat tensors are laid out with all copies of degree l contiguous:

```
[n_0 copies of (2·0+1) | n_1 copies of (2·1+1) | n_2 copies of (2·2+1) | ...]
[   l=0 block         |      l=1 block         |      l=2 block         | ...]
```

Within each degree block, features are stored as (n_l, 2l+1) — multiplicity first, then m-components. When unpacked, `irreps.unpack_features(flat)` returns a dict mapping degree l to tensors of shape (batch, n_l, 2l+1).

**Rationale**: EquivariantLinear applies a weight matrix W_l to the multiplicity dimension of each degree, making the layout critical for efficiency and correctness.

### Real Basis with e3nn-Compatible Phase Factor

SH and WignerD output real-valued basis elements, not complex. The conversion from complex to real spherical harmonics includes a global phase factor (-1j)^l (the e3nn convention). This ensures:

1. **Spherical harmonics** are real-valued functions of direction
2. **Wigner D-matrices** are real-valued rotation matrices in the real basis
3. **Clebsch-Gordan coefficients** remain real

The phase factor makes CG coefficients real, which is essential: it means equivariant tensor products stay in real arithmetic without ever touching complex numbers in the forward pass.

**For downstream users**: CG + WignerD are mutually consistent. You do not need to manually account for phase factors; the library handles it internally.

---

## Module Reference

### IrrepStructure — Irrep Configuration and Memory Layout

**What it does**: Describes the irreducible representation (irrep) structure of a steerable feature tensor. Specifies how many copies of each degree l are present, and provides utilities for slicing, unpacking, and validating tensors.

**Constructor**:
```python
irreps = IrrepStructure([(n_0, l_0), (n_1, l_1), ...])
# Example: IrrepStructure([(2, 0), (3, 1), (1, 2)])
# means: 2 scalars, 3 vectors, 1 quadrupole
```

**Key properties and methods**:
- `total_dim`: Total flattened dimension (sum of n_l * (2l+1))
- `l_max`: Maximum degree present
- `dim(l)`, `num_irreps(l)`: Dimension and multiplicity for degree l
- `slice(l)`: Python slice object for indexing degree l in a flat tensor
- `degrees`: List of degrees present
- `unpack_features(flat)`: Dict mapping l → tensor of shape (batch, n_l, 2l+1)
- `pack_features(feature_dict)`: Inverse of unpack; concatenates into flat tensor
- `with_gates()`: Augmented structure with one extra scalar gate per non-scalar channel (for GatedNonlinearity)
- `validate_compatible(other)`: Check that other is a valid output structure for EquivariantLinear (output degrees ⊆ input degrees)
- `__add__`: Concatenate two IrrepStructures, combining multiplicities for shared degrees

**Usage**:
```python
irreps_in = IrrepStructure([(2, 0), (3, 1)])   # 2 scalars + 3 vectors
x = torch.randn(batch, irreps_in.total_dim)
unpacked = irreps_in.unpack_features(x)        # {0: (batch, 2, 1), 1: (batch, 3, 3)}
features_l1 = unpacked[1]                       # (batch, 3, 3) — 3 vectors, 3 m-components each
```

---

### SphericalHarmonics — Real Spherical Harmonics Y_l^m

**What it does**: Evaluates real spherical harmonics at unit directions. Given a batch of unit vectors (x, y, z), returns all Y_l^m up to degree L_max, ordered by degree and m.

**Constructor**:
```python
sh = SphericalHarmonics(l_max=2)
```

**Forward signature**:
```python
Y = sh(directions)  # directions: (batch, 3)
                    # Y: (batch, (l_max+1)^2)
```

The output is ordered as [Y_0^0, Y_1^{-1}, Y_1^0, Y_1^1, Y_2^{-2}, ..., Y_{l_max}^{l_max}], concatenated by degree.

**Usage**:
```python
import torch
from se3_transformer import SphericalHarmonics

sh = SphericalHarmonics(l_max=2)
# Evaluate at z-axis (0, 0, 1)
directions = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
Y = sh(directions)  # shape (1, 9) for (l_max=2)
```

---

### WignerD — Rotation Matrices D^(l)(R)

**What it does**: Computes Wigner D-matrices D^(l)(R) for rotations R. These are the fundamental representation matrices: they rotate steerable features from degree l. The library uses Euler-angle decomposition (ZYZ convention) with stable small-d matrix recurrence.

**Constructor**:
```python
wd = WignerD(l_max=2)
```

**Forward signature**:
```python
D_matrices = wd(R)  # R: (batch, 3, 3) rotation matrices
                    # output: list [D^(0), D^(1), ..., D^(l_max)]
                    # D^(l): (batch, 2l+1, 2l+1)
```

**Key properties**:
- **Homomorphism**: D(R1) @ D(R2) = D(R1 @ R2) for any rotations
- **Orthogonality**: D(R)^T @ D(R) = I
- **Identity**: D(I) = I

**Usage**:
```python
from se3_transformer import WignerD, random_rotation

wd = WignerD(l_max=2)
R = random_rotation(batch_size=4)  # (4, 3, 3)
D_list = wd(R)
D_l1 = D_list[1]  # (4, 3, 3) — vector representation
```

---

### CGTensorProduct — Learnable CG Tensor Product

**What it does**: Couples two steerable features via Clebsch-Gordan coefficients with learnable path weights. For each valid coupling path (l1, l2) → l_out satisfying |l1-l2| ≤ l_out ≤ l1+l2, applies CG contraction weighted by a learnable tensor.

**Constructor**:
```python
tp = CGTensorProduct(
    irreps_in1=IrrepStructure([(2, 0), (1, 1)]),
    irreps_in2=IrrepStructure([(1, 1)]),
    irreps_out=IrrepStructure([(2, 0), (3, 1), (1, 2)]),
    path_selection='full'  # or list of (l1, l2, l_out) tuples
)
```

**Forward signature**:
```python
y = tp(x1, x2)  # x1: (batch, total_dim_in1)
                # x2: (batch, total_dim_in2)
                # y: (batch, total_dim_out)
```

**Properties**:
- `num_paths`: Number of coupling paths (learnable weight tensors)

**Equivariance guarantee**:
```
TP(D(R)x1, D(R)x2) = D(R) TP(x1, x2)
```

**Usage**:
```python
from se3_transformer import CGTensorProduct, IrrepStructure

irreps_in1 = IrrepStructure([(1, 0), (1, 1)])  # 1 scalar, 1 vector
irreps_in2 = IrrepStructure([(1, 1)])          # 1 vector
irreps_out = IrrepStructure([(1, 0), (1, 1), (1, 2)])  # scalar + vector + quadrupole

tp = CGTensorProduct(irreps_in1, irreps_in2, irreps_out)
x1 = torch.randn(batch, irreps_in1.total_dim)
x2 = torch.randn(batch, irreps_in2.total_dim)
y = tp(x1, x2)  # (batch, irreps_out.total_dim)
```

---

### EquivariantLinear — Block-Diagonal Equivariant Linear Map

**What it does**: Applies a block-diagonal SO(3)-equivariant linear transformation. For each degree l present in both input and output, applies a learnable weight matrix W_l to the multiplicity dimension. Bias is applied only to scalars (l=0) since bias on higher degrees breaks equivariance.

**Constructor**:
```python
lin = EquivariantLinear(
    irreps_in=IrrepStructure([(3, 0), (2, 1), (1, 2)]),
    irreps_out=IrrepStructure([(2, 0), (1, 1)]),
    bias=True
)
```

**Forward signature**:
```python
y = lin(x)  # x: (batch, total_dim_in)
            # y: (batch, total_dim_out)
```

**Constraints**:
- Output degrees must be a subset of input degrees (validated in constructor via `validate_compatible`)
- Multiplicities can change freely per degree
- Bias only for l=0

**Equivariance guarantee**:
```
W(D(R)x) = D(R) W(x)
```

**Usage**:
```python
from se3_transformer import EquivariantLinear, IrrepStructure

irreps_in = IrrepStructure([(4, 0), (2, 1)])
irreps_out = IrrepStructure([(3, 0), (1, 1)])

lin = EquivariantLinear(irreps_in, irreps_out, bias=True)
x = torch.randn(batch, irreps_in.total_dim)
y = lin(x)  # (batch, irreps_out.total_dim)
```

---

### GatedNonlinearity — Equivariant Nonlinearity

**What it does**: Applies an equivariant pointwise nonlinearity. Two modes:
- **'norm'**: Scalar features get SiLU; higher-degree features are gated by the smooth function σ(||f||) · f / (||f|| + ε)
- **'gate'**: Input includes extra gate scalars (one per non-scalar channel). Scalars get SiLU; higher-degree features multiplied by σ(gate_scalar). Gate scalars are consumed (not in output).

**Constructor**:
```python
nl_norm = GatedNonlinearity(
    irreps=IrrepStructure([(2, 0), (1, 1)]),
    mode='norm',
    activation='silu',
    eps=1e-8
)

nl_gate = GatedNonlinearity(
    irreps=IrrepStructure([(2, 0), (1, 1)]),
    mode='gate',
    activation='silu',
    gate_activation='sigmoid'
)
```

**Forward signature**:
```python
# norm mode
y = nl_norm(x)  # x: (batch, irreps.total_dim)
                # y: (batch, irreps.total_dim)

# gate mode
irreps_with_gates = irreps.with_gates()  # (2+1, 0) + (1, 1) → (3, 0) + (1, 1)
y = nl_gate(x)  # x: (batch, irreps_with_gates.total_dim)
                # y: (batch, irreps.total_dim)
```

**Equivariance guarantee**:
```
σ(D(R)x) = D(R) σ(x)
```

Both modes preserve this property: the norm and gate operations commute with rotation.

**Usage**:
```python
from se3_transformer import GatedNonlinearity, IrrepStructure

irreps = IrrepStructure([(2, 0), (1, 1)])

# Norm-based
nl = GatedNonlinearity(irreps, mode='norm', activation='silu')
x = torch.randn(batch, irreps.total_dim)
y = nl(x)

# Gate-based (adds gates internally)
nl_gated = GatedNonlinearity(irreps, mode='gate')
irreps_input = irreps.with_gates()  # asks for gates
x_with_gates = torch.randn(batch, irreps_input.total_dim)
y = nl_gated(x_with_gates)  # gates are consumed
```

---

## How Modules Connect

The modules form a directed dependency graph:

```
IrrepStructure (configuration)
       ↑
       ├─→ SphericalHarmonics (evaluate basis)
       ├─→ WignerD (rotation matrices)
       ├─→ CGTensorProduct (equivariant bilinear map)
       │     ├─ uses: IrrepStructure, CG coefficients
       │     └─ composed with EquivariantLinear in networks
       │
       ├─→ EquivariantLinear (equivariant linear map)
       │     └─ uses: IrrepStructure
       │
       └─→ GatedNonlinearity (equivariant nonlinearity)
             ├─ uses: IrrepStructure
             └─ composed after EquivariantLinear
```

**Forward flow in a network layer**:
```
input → EquivariantLinear → GatedNonlinearity → CGTensorProduct → output
         (transforms space)  (injects nonlinearity) (couples features)
```

**Verification flow**:
```
SphericalHarmonics + WignerD → verify SH transformation law
                      ↓
                 CGTensorProduct → verify CG equivariance
                      ↓
              EquivariantLinear → verify linear equivariance
                      ↓
              GatedNonlinearity → verify composition equivariance
```

---

## Equivariance Convention

This section explains what equivariance means mathematically and how the library implements it.

### Representation Homomorphism

The Wigner D-matrix is a **group homomorphism** from SO(3) to GL(2l+1):

```
D(R1) @ D(R2) = D(R1 @ R2)
```

This is a fundamental property: it ensures that composing rotations composes their representations.

### Feature Rotation

A steerable feature f^(l) of degree l rotates as:

```
f_rotated = D(R) @ f
```

This is the contract: if you rotate the physical space by R, the feature vector rotates by D(R).

### CG Equivariance

The tensor product TP(f1, f2) from two steerable features is equivariant:

```
TP(D(R)f1, D(R)f2) = D(R) TP(f1, f2)
```

This holds because Clebsch-Gordan coefficients are the unique isomorphism between the tensor product and direct sum of irreps. The coupling is "hard-wired" into the geometry.

### Basis Convention Compatibility

**Spherical Harmonics** and **Wigner D** use different conventions:
- **SH**: Computes real spherical harmonics Y_l^m via associated Legendre polynomials
- **WignerD**: Computes D^(l) by converting from complex basis via unitary transformation U (with (-1j)^l phase factor)

These are **not** the same basis transformation. However, **they are mutually consistent**:

1. The Clebsch-Gordan coefficients computed in `cg_coefficients.py` also use the e3nn-compatible phase factor
2. When you couple features via CGTensorProduct, the CG coefficients match the WignerD basis
3. When you rotate features via WignerD and then couple them, you get the same result as coupling first then rotating

**For users**: You do not need to worry about phase factors. The library handles internal consistency. If you mix SH and WignerD and CG in the same calculation, equivariance is preserved by design.

---

## Testing

### Running the Test Suite

```bash
pytest tests/ -v                          # Run all tests
pytest tests/test_wigner_d.py -v          # Run one module
pytest tests/test_cg_tensor_product.py::test_equivariance -v  # One test
```

### What the Tests Cover

Each module has tests for:
- **Analytical values**: Known exact results (Y_0^0 = 1/(2√π), D^(0)(R) = 1, etc.)
- **Equivariance**: ||f(D(R)x) - D(R)f(x)|| < 1e-5 over 100 random rotations
- **Edge cases**: theta=0 (identity), theta=π (half-turn), zero-norm features
- **Gradient flow**: torch.autograd.gradcheck passes (verifies autodiff correctness)
- **Homomorphism/Orthogonality**: D(R1) @ D(R2) = D(R1 @ R2), D^T @ D = I

### Integration Tests

The test suite includes cross-module checks:
- Spherical harmonics transformation law: Y_l^m(R^{-1}n) = Σ_m' D^(l)_{m'm}(R) Y_l^{m'}(n)
- End-to-end composition: EquivariantLinear → GatedNonlinearity → CGTensorProduct, verify the composition is equivariant
- Comparison: WignerD via Euler angles vs. matrix exponential (cross-validation)

---

## Known Limitations

### Not Included in Phase 1

The following are deferred to later phases:

- **SE(3) Equivariance** (Phase 2+): Phase 1 handles SO(3) only (rotations). SE(3) (rotations + translations) requires additional machinery.
- **Equivariant Attention** (Phase 2): The transformer mechanism that uses these primitives.
- **Performance Optimization** (Phase 3+): Sparse tensor paths, eSCN-style SO(2) reduction, custom CUDA kernels. Current implementation prioritizes correctness.
- **Gauge Invariance** (Phase 5+): Technical extension for ray prediction on fiber bundles.

### Basis Convention Difference (SH vs. D)

While mathematically consistent, spherical harmonics and Wigner D use different internal representations:
- **SH**: Directly computed as real-valued functions of direction
- **WignerD**: Computed in complex basis, then converted to real via unitary U matrix

This internal difference is **not visible to users**. CG coefficients are the interface: they bridge both representations. If you need to mix SH and D directly (e.g., reconstructing a field from harmonic coefficients), verify that your basis choices are consistent.

### Numerical Precision

All computations are done in float64 internally to ensure stability. When cast to float32 or other precisions, numerical errors may accumulate, especially at high L_max (L > 5). For training, float32 is standard; for validation and testing, use float64 when precision matters.

---

## Next Steps: Phase 2

Phase 2 builds **SE(3)-Equivariant Attention** using these primitives. The roadmap indicates:

- Attention mechanism that respects SO(3) equivariance on token features
- Extension to SE(3) to handle translations (camera positions)
- Integration into multi-view transformer architecture
- Application to 3D reconstruction (depth maps, ray maps, camera poses)

The Phase 1 API is designed to support Phase 2 without rework. If you find limitations when building Phase 2, that indicates a gap in Phase 1's API design.

---

## References

- **Spherical Harmonics**: Varshalovich et al., *Quantum Theory of Angular Momentum* (standard reference)
- **Wigner D-matrices**: Edmonds, *Angular Momentum in Quantum Mechanics* (textbook)
- **Clebsch-Gordan Coefficients**: Sakurai, *Modern Quantum Mechanics*; also e3nn documentation
- **SO(3) Equivariance**: Weiler et al., "Learning SO(3) Equivariant Representations with Spherical Harmonics" (2018)
- **e3nn Library**: https://github.com/e3nn/e3nn (open-source reference implementation)

---

## Quick Reference: API Summary

| Module | Input | Output | Learnable | Equivariant |
|--------|-------|--------|-----------|-------------|
| SphericalHarmonics | directions (batch, 3) | Y (batch, (L+1)^2) | No | – |
| WignerD | R (batch, 3, 3) | D^(l) list | No | D(R1)D(R2)=D(R1R2) |
| CGTensorProduct | x1, x2 (batch, dim) | y (batch, dim) | Yes | TP(Dx1,Dx2)=D(TP(x1,x2)) |
| EquivariantLinear | x (batch, dim) | y (batch, dim) | Yes | W(Dx)=D(Wx) |
| GatedNonlinearity | x (batch, dim) | y (batch, dim) | No | σ(Dx)=D(σ(x)) |

---

**For PhD students**: Read this document once, then refer to individual module docstrings as you use them. When debugging equivariance issues, always check: (1) IrrepStructure is consistent, (2) rotations are being applied via WignerD, (3) features are coupled via CG. If all three are correct, equivariance is guaranteed by design.
