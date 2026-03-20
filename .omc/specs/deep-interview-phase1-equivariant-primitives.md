# Deep Interview Spec: Phase 1 — Equivariant Primitives Library

## Metadata
- Interview ID: di-phase1-equiv-primitives
- Rounds: 6
- Final Ambiguity Score: 14%
- Type: greenfield
- Generated: 2026-03-20
- Threshold: 20%
- Status: PASSED

## Clarity Breakdown
| Dimension | Score | Weight | Weighted |
|-----------|-------|--------|----------|
| Goal Clarity | 0.90 | 0.40 | 0.36 |
| Constraint Clarity | 0.85 | 0.30 | 0.26 |
| Success Criteria | 0.80 | 0.30 | 0.24 |
| **Total Clarity** | | | **0.86** |
| **Ambiguity** | | | **0.14** |

## Goal
Build a complete library of SO(3)-equivariant neural network primitives in pure PyTorch (no e3nn dependency), supporting arbitrary maximum spherical harmonic degree L. This library implements the 5 foundational modules specified in Phase 1 of the SE(3)-Equivariant Transformers roadmap, serving as the mathematical and computational foundation for the equivariant transformer architecture in later phases.

## Modules to Implement

### 1. `SphericalHarmonics`
- Evaluate real spherical harmonics Y_l^m(theta, phi) for arbitrary degree l
- Batched evaluation Y_l^m(n_hat) for unit vectors n_hat in S^2
- Output shape: `(batch, (L_max+1)^2)` — all harmonics up to L_max concatenated
- Use associated Legendre polynomials with proper normalization
- Support both (theta, phi) and Cartesian unit vector inputs

### 2. `WignerD`
- Compute Wigner D-matrices D^(l)(R) from rotation matrices or quaternions
- Support axis-angle, Euler angle (ZYZ), rotation matrix, and quaternion inputs
- Use Lie algebra generators J_x, J_y, J_z in the type-l irrep
- Precompute and cache for repeated rotations
- Verify homomorphism: D^(l)(R1 R2) = D^(l)(R1) D^(l)(R2)
- Verify orthogonality: D^(l)(R)^-1 = D^(l)(R)^T

### 3. `CGTensorProduct`
- Implement Clebsch-Gordan tensor product: R^(2l1+1) x R^(2l2+1) -> direct sum of R^(2l+1)
- Compute CG coefficients C^{l1 m1, l2 m2}_{l m} from scratch
- Support learnable (weighted) tensor products with path weights w_{l1,l2,l}
- Configurable path selection (full vs sparse coupling)
- CG coefficients are fixed; only path weights are learned

### 4. `EquivariantLinear`
- Block-diagonal linear layer respecting irrep structure (Schur's lemma)
- Acts on multiplicity dimension, not the m index
- Input/output specified by irrep structure tuples (n_0, n_1, ..., n_L)
- Parameter count: sum_l(n'_l * n_l), independent of 2l+1

### 5. `GatedNonlinearity`
- Norm-based activation: sigma(||f^l||) * f^l / (||f^l|| + eps) for l > 0
- Gated nonlinearity: sigma(s_l) * f^l using auxiliary scalar gates
- Standard pointwise nonlinearities (SiLU, GELU) for l=0 features
- Support both norm-based and gated modes

## Constraints
- **Language/Framework**: Pure PyTorch — no e3nn or other equivariant NN libraries
- **L_max**: Arbitrary — implementation must be general for any non-negative integer L
- **Project layout**: Python package at `src/se3_transformer/` with one file per module
- **Testing**: pytest in `tests/` directory
- **Dependencies**: Only PyTorch + standard scientific Python (numpy, scipy for reference values in tests)
- **Location**: `/Users/dantelok/Desktop/se3-equivariant-transformers/`

## Non-Goals
- No SE(3)-equivariant attention (Phase 2)
- No architecture integration with DINOv2 (Phase 3)
- No Lie group loss functions (Phase 4)
- No ray prediction / fiber bundle implementation (Phase 5)
- No training pipeline (Phase 6)
- No e3nn compatibility layer or wrappers

## Acceptance Criteria
- [ ] All 5 modules implemented and importable from `se3_transformer`
- [ ] **Equivariance tests**: For each equivariant module, verify ||f(D(R)x) - D(R)f(x)|| < 1e-5 for random rotations R
- [ ] **Analytical value tests**: SphericalHarmonics match known Y_l^m values at standard angles; CG coefficients match textbook values (e.g., 1x1 -> 0+1+2 decomposition = dot product + cross product + traceless symmetric)
- [ ] **Edge case tests**: Numerical stability at theta=0 (identity rotation) and theta=pi (half-turn); zero-norm features in gated nonlinearity
- [ ] **Gradient tests**: All modules support autograd; torch.autograd.gradcheck passes
- [ ] **Benchmarks**: Timing for CG tensor products at various L_max values (L=1,2,3,4,5)
- [ ] **Homomorphism verification**: D^(l)(R1*R2) == D^(l)(R1) @ D^(l)(R2) within tolerance
- [ ] **Orthogonality verification**: D^(l)(R)^T @ D^(l)(R) == I within tolerance
- [ ] Package installable with `__init__.py` exporting all modules

## Assumptions Exposed & Resolved
| Assumption | Challenge | Resolution |
|------------|-----------|------------|
| Should use e3nn | From scratch vs library? | From scratch in pure PyTorch for full control and educational value |
| L_max = 3 is enough | Hardcode vs general? | Arbitrary L — general implementation |
| Only equivariance tests needed | What level of verification? | Full test suite: equivariance + analytical + edge cases + gradients + benchmarks |
| Start with subset of modules | All 5 at once or incremental? | All 5 Phase 1 modules in one pass |
| Flat file structure | How to organize? | src/ package layout with pytest |

## Technical Context
- Project lives at `/Users/dantelok/Desktop/se3-equivariant-transformers/`
- No existing code — greenfield implementation
- Reference docs in `docs/` cover mathematical prerequisites (8 markdown files on groups, Lie algebras, representation theory, spherical harmonics, CG decomposition, equivariant NNs, fiber bundles)
- Reference PDFs: SE(3)-Transformers paper, Topological Autoencoders, Riemannian Score-Based Generative Modelling, Topology Layer for ML, Spectral Theory of Cellular Sheaves

## Ontology (Key Entities)
| Entity | Fields | Relationships |
|--------|--------|---------------|
| Irrep | degree l, dimension 2l+1 | Composed via CG tensor product |
| Steerable Feature | type l, multiplicity n_l, values R^(n_l x (2l+1)) | Transforms under D^(l)(R) |
| Rotation | R in SO(3), parameterized as matrix/quaternion/axis-angle/Euler | Acts on features via Wigner D |
| CG Coefficient | C^{l1 m1, l2 m2}_{l m} | Couples two irreps into output irreps |
| Irrep Structure | tuple (n_0, n_1, ..., n_L) | Defines input/output of equivariant layers |

## Interview Transcript
<details>
<summary>Full Q&A (6 rounds)</summary>

### Round 1
**Q:** What is the specific piece of this project you want to work on right now?
**A:** Phase 1: Primitives — building SphericalHarmonics, WignerD, CGTensorProduct, EquivariantLinear, GatedNonlinearity modules
**Ambiguity:** 70% (Goal: 0.55, Constraints: 0.10, Criteria: 0.15)

### Round 2
**Q:** Do you want to build on top of e3nn or implement everything from scratch in pure PyTorch?
**A:** From scratch (PyTorch) — full control and educational value
**Ambiguity:** 57% (Goal: 0.60, Constraints: 0.45, Criteria: 0.15)

### Round 3
**Q:** Is numerical equivariance verification your primary acceptance criterion, or do you also want analytical value tests?
**A:** Full test suite — equivariance + analytical + edge cases + gradients + benchmarks
**Ambiguity:** 38% (Goal: 0.65, Constraints: 0.50, Criteria: 0.70)

### Round 4 (Contrarian Mode)
**Q:** Do you actually need all 5 Phase 1 modules right now, or would starting with just the mathematical foundations be enough?
**A:** All 5 modules — complete Phase 1 as specified
**Ambiguity:** 30% (Goal: 0.85, Constraints: 0.50, Criteria: 0.70)

### Round 5
**Q:** What maximum spherical harmonic degree (L_max) should the implementation support?
**A:** Arbitrary L — general implementation supporting any L_max
**Ambiguity:** 24% (Goal: 0.85, Constraints: 0.70, Criteria: 0.70)

### Round 6 (Simplifier Mode)
**Q:** Where should this code live? Package structure or flat? pytest?
**A:** Package: src/ layout with pytest
**Ambiguity:** 14% (Goal: 0.90, Constraints: 0.85, Criteria: 0.80)

</details>
