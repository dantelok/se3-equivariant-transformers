# Plan: Phase 1 — Equivariant Primitives Library

## Source Spec
`.omc/specs/deep-interview-phase1-equivariant-primitives.md`

## Requirements Summary
Build 5 SO(3)-equivariant neural network primitive modules in pure PyTorch (no e3nn), supporting arbitrary L_max, organized as a Python package at `src/se3_transformer/`, with comprehensive pytest test suite including equivariance verification, analytical value checks, edge cases, gradient checks, and benchmarks.

## RALPLAN-DR Summary

### Principles
1. **Mathematical correctness first** — Every module must be provably correct against known analytical results before optimizing for performance
2. **Bottom-up dependency order** — Build modules in dependency order: SH → WignerD → CG → EquivariantLinear → GatedNonlinearity, since each builds on the previous
3. **Equivariance as the invariant** — The equivariance property ||f(D(R)x) - D(R)f(x)|| < eps is the non-negotiable acceptance criterion for every module
4. **General over specialized** — Support arbitrary L rather than hardcoding, even if it requires more careful implementation
5. **Test-driven development** — Write tests alongside or before each module to catch mathematical errors early

### Decision Drivers
1. **Dependency chain** — SphericalHarmonics and WignerD are prerequisites for CG coefficients; CG is prerequisite for CGTensorProduct; all are prerequisites for EquivariantLinear and GatedNonlinearity
2. **Numerical stability** — Associated Legendre polynomials, small-d matrices, and CG recurrences all have known numerical pitfalls at boundary values (theta=0, theta=pi, high L)
3. **Autograd compatibility** — All operations must be differentiable through PyTorch autograd; this constrains implementation choices (no numpy in forward pass, careful with in-place ops)

### Viable Options

#### Option A: Sequential module-by-module with API skeleton sprint (Recommended)
Design all module signatures and IrrepStructure API upfront (Step 0.5), then build each module fully (implementation + tests) in dependency order.

**Pros:**
- Each module is verified before being used as a dependency
- Bugs are caught early and localized
- Natural checkpoints — each completed module is independently useful
- API skeleton sprint prevents IrrepStructure rework by validating downstream API ergonomics before implementation

**Cons:**
- No parallelism in implementation
- Slightly more upfront design work (but prevents rework)

#### Option B: All modules first, then all tests
Implement all 5 modules, then write the comprehensive test suite.

**Pros:**
- Faster initial implementation
- Can see the full API surface before testing

**Cons:**
- Mathematical bugs compound — an error in CG coefficients propagates to tensor products
- Harder to debug failures when multiple untested modules interact
- **Invalidation rationale:** For a math-heavy library where correctness is paramount, deferring testing until after all implementation is a significant risk. A CG coefficient error would silently corrupt every downstream module.

## Acceptance Criteria
- [ ] `from se3_transformer import SphericalHarmonics, WignerD, CGTensorProduct, EquivariantLinear, GatedNonlinearity` works
- [ ] Equivariance: ||f(D(R)x) - D(R)f(x)|| < 1e-5 for 100 random rotations, for each equivariant module
- [ ] Analytical: Y_0^0 = 1/(2*sqrt(pi)), Y_1^0(z-axis) = sqrt(3/(4*pi)), etc.
- [ ] Analytical: CG(l1=1,l2=1→l=0) produces dot product; CG(1,1→1) produces cross product
- [ ] Edge cases: theta=0 (identity), theta=pi (half-turn), zero-norm features
- [ ] Gradients: torch.autograd.gradcheck passes for all modules at L_max=2
- [ ] Benchmarks: CG tensor product timing at L=1,2,3,4,5 logged
- [ ] Homomorphism: D^(l)(R1@R2) == D^(l)(R1) @ D^(l)(R2), tolerance 1e-6
- [ ] Orthogonality: D^(l)(R)^T @ D^(l)(R) == I, tolerance 1e-6

## Implementation Steps

### Step 0: Project scaffolding
Create project structure:
```
se3-equivariant-transformers/
├── src/
│   └── se3_transformer/
│       ├── __init__.py
│       ├── spherical_harmonics.py
│       ├── wigner_d.py
│       ├── cg_coefficients.py
│       ├── cg_tensor_product.py
│       ├── equivariant_linear.py
│       ├── gated_nonlinearity.py
│       └── utils.py              # rotation conversions, irrep structure helpers
├── tests/
│   ├── conftest.py               # shared fixtures (see below)
│   ├── test_spherical_harmonics.py
│   ├── test_wigner_d.py
│   ├── test_cg_coefficients.py
│   ├── test_cg_tensor_product.py
│   ├── test_equivariant_linear.py
│   ├── test_gated_nonlinearity.py
│   └── test_benchmarks.py
├── pyproject.toml
└── README.md (minimal)
```

### Step 0.5: API Skeleton Sprint (Architect recommendation)
**Purpose:** Validate `IrrepStructure` design against downstream module signatures before any implementation begins. Prevents the most likely rework scenario (IrrepStructure insufficient for downstream modules).

Write signatures only (no implementations) for all downstream modules (`CGTensorProduct.forward()`, `EquivariantLinear.forward()`, `GatedNonlinearity.forward()`) and write a pseudotest that exercises `IrrepStructure` API:

```python
# Validates API ergonomics before implementation
irreps = IrrepStructure([(2, 0), (3, 1), (1, 2)])  # 2 scalars, 3 vectors, 1 quadrupole
x = torch.randn(batch, irreps.total_dim)
# Verify slicing: x[:, irreps.slice(l=1)] gives all type-1 features as (batch, 3*3)
# Verify reshape: x[:, irreps.slice(l=1)].view(batch, 3, 3) gives (batch, n_1, 2*1+1)
```

**This step forces decisions on:**
- Degree-first memory layout (mandated — see Tensor Layout Convention below)
- `IrrepStructure` methods: `total_dim`, `slice(l)`, `dim(l)`, `num_irreps(l)`, `l_max`, `__add__`, `with_gates()`, `validate_compatible()`

### Phase Convention (MANDATORY)

**Condon-Shortley phase convention** is used throughout all modules. This means the associated Legendre polynomials include the (-1)^m Condon-Shortley phase factor. This is the standard convention in physics (Sakurai, Varshalovich) and in e3nn. All modules MUST use this consistently — a mismatch between SH and CG phases will produce silent equivariance-breaking bugs.

### m-Ordering Convention (MANDATORY)

Within each degree-l block, the magnetic quantum number m runs from **-l to +l** (ascending order). This gives the ordering: m = -l, -l+1, ..., -1, 0, 1, ..., l-1, l. This is the convention used by e3nn and most equivariant NN libraries.

### Tensor Layout Convention (MANDATORY)

**Degree-first ordering:** All `n_l` copies of degree `l` are stored contiguously in the flat tensor. Within each degree block, features are stored as `(n_l, 2l+1)`, with multiplicity as the outer dimension.

Example for `IrrepStructure([(2, 0), (3, 1), (1, 2)])`:
```
Flat tensor layout: [s0, s1 | v0_x,v0_y,v0_z, v1_x,v1_y,v1_z, v2_x,v2_y,v2_z | q0_0,q0_1,q0_2,q0_3,q0_4]
                     -------- ------------------------------------------------- -----------------------
                      l=0 (2×1=2)            l=1 (3×3=9)                          l=2 (1×5=5)
Total dim = 2 + 9 + 5 = 16
```

**Rationale:** Degree-first layout makes `EquivariantLinear` (which applies `W_l @ features_of_degree_l` across multiplicity) a single `einsum('ij,bmj->bmi', W_l, features_l)` per degree, with contiguous memory access.

### conftest.py — Shared test fixtures
- `random_rotation_batch(batch_size=100)`: Generate batch of 100 uniform random SO(3) rotations for equivariance tests (batched, not 100 separate tests)
- `equivariance_tolerance`: 1e-5 (float32) / 1e-10 (float64)
- `analytical_tolerance`: 1e-12 (compared against exact known values)
- `random_steerable_features(irreps, batch_size)`: Generate random features with given IrrepStructure
- `apply_wigner_d(features, irreps, rotations)`: Apply Wigner D rotation to steerable features (shared helper for equivariance tests)

### Step 1: `utils.py` — Rotation utilities and IrrepStructure
- `quaternion_to_matrix(q)`: Unit quaternion → 3x3 rotation matrix
- `matrix_to_quaternion(R)`: Rotation matrix → unit quaternion
- `axis_angle_to_matrix(axis_angle)`: Axis-angle vector → rotation matrix (Rodrigues)
- `euler_to_matrix(alpha, beta, gamma)`: ZYZ Euler angles → rotation matrix
- `matrix_to_euler(R)`: Rotation matrix → ZYZ Euler angles
- `random_rotation(batch_size)`: Sample uniform random SO(3) rotations (QR decomposition or quaternion method)
- `IrrepStructure` dataclass with full API:
  - `total_dim` property — sum of n_l * (2l+1)
  - `slice(l)` method — returns the Python slice into the flat tensor for all features of degree l
  - `dim(l)` property — returns n_l * (2l+1) for degree l
  - `num_irreps(l)` property — returns n_l (multiplicity)
  - `l_max` property — maximum degree
  - `__add__` / concatenation — for combining irrep structures
  - `with_gates()` method — returns augmented IrrepStructure with extra gate scalars for GatedNonlinearity
  - `validate_compatible(other)` — checks structural compatibility for EquivariantLinear (same set of l values)
  - `pack_features(feature_dict)` / `unpack_features(flat_tensor)` — single source of truth for memory layout

### Step 2: `spherical_harmonics.py` — Real spherical harmonics
- `associated_legendre(l, m, x)`: Compute P_l^m(x) via recurrence relation, numerically stable
- `spherical_harmonics(l_max, directions)`: Evaluate all Y_l^m up to l_max for batch of unit vectors
  - Input: `directions` shape `(batch, 3)` — unit vectors
  - Output: shape `(batch, (l_max+1)^2)` — concatenated harmonics, ordered by degree (all m for l=0, then all m for l=1, etc.)
  - Convert Cartesian (x,y,z) → (theta, phi) internally
- Key recurrence: P_{l+1}^m(x) = ((2l+1)x P_l^m(x) - (l+m) P_{l-1}^m(x)) / (l-m+1)
- Normalization: N_l^m = sqrt((2l+1)/(4*pi) * (l-m)!/(l+m)!)
- Handle m > 0 (cos(m*phi)), m = 0, m < 0 (sin(|m|*phi)) cases

**Tests (test_spherical_harmonics.py):**
- Known values at standard directions (z-axis, x-axis, (1,1,1)/sqrt(3))
- Orthonormality: integral over S^2 of Y_l1^m1 * Y_l2^m2 ≈ delta (via Monte Carlo)
- Transformation law: Y_l^m(R^{-1} n) = sum_m' D^(l)_{m'm}(R) Y_l^{m'}(n) — **mark as `@pytest.mark.skip(reason="requires WignerD — tested in Step 9 integration tests")` until WignerD is complete, then move to integration tests in Step 9**
- Gradient check

### Step 3: `wigner_d.py` — Wigner D-matrices

**Primary approach: Euler-angle small-d matrix decomposition** (per roadmap recommendation and standard literature convention).

The Wigner D-matrix decomposes as:
$$D^{(l)}_{m'm}(\alpha, \beta, \gamma) = e^{-im'\alpha} d^{(l)}_{m'm}(\beta) e^{-im\gamma}$$

- `small_d_matrix(l, beta)`: Compute the Wigner small-d matrix d^(l)(beta)
  - Use the well-known recurrence for d^(l)_{m'm}(beta) based on the recursion from l-1
  - Alternative: direct formula via Jacobi polynomials
  - Numerically stable for all beta including beta=0 and beta=pi
- `wigner_d_matrix(l, R)`: Compute D^(l)(R) for rotation matrix R
  - Decompose R → ZYZ Euler angles (alpha, beta, gamma) via `matrix_to_euler()`
  - Compute D^(l) = diag(e^{-im'*alpha}) @ d^(l)(beta) @ diag(e^{-im*gamma})
  - Convert from complex to real spherical harmonic basis
- `wigner_d_matrices(l_max, R)`: Compute all D^(l) for l=0,...,l_max
- Support batch of rotations: input `(batch, 3, 3)`, output list of `(batch, 2l+1, 2l+1)`
- Cache small-d recurrence coefficients per l

**Cross-validation:** Implement matrix exponential approach (via Lie algebra generators) as a test utility to cross-check the Euler-angle implementation.

**Rationale for Euler-angle approach over matrix exponential:**

Note: The roadmap's mathematical derivation (lines 194-203) presents the Lie algebra / matrix exponential formula, and the spec (line 36) mentions Lie algebra generators. The roadmap line 206-207 references e3nn's Euler-angle API, which is not directly applicable since we build from scratch. We choose the Euler-angle small-d approach as the primary implementation because:

1. Standard in from-scratch implementations in the field (MACE, NequIP use this approach)
2. O((2l+1)^2) vs O((2l+1)^3) complexity — significant for higher L
3. Easier to validate against textbook reference tables (Edmonds, Sakurai, Varshalovich all tabulate small-d)
4. Avoids the complex-to-real basis conversion for Lie algebra generators, which is a common source of phase convention bugs

The matrix exponential approach is retained as a cross-validation tool in tests to ensure both methods agree.

**Real-to-complex basis conversion:** Use the standard unitary transformation matrix U that maps complex spherical harmonics to real spherical harmonics. Explicitly: compute D in the complex SH basis via the Euler-angle formula (which naturally produces complex D-matrices), then apply D_real = U @ D_complex @ U†. The U matrix has known entries (see Varshalovich Ch. 5 or e3nn source). This is Interpretation A from standard references — compute in complex basis, then convert.

**Tests (test_wigner_d.py):**
- D^(0)(R) = 1 for all R
- D^(1)(R) = R (the 3x3 rotation matrix itself, in the right basis)
- Homomorphism: D^(l)(R1 @ R2) == D^(l)(R1) @ D^(l)(R2)
- Orthogonality: D^(l)(R)^T @ D^(l)(R) == I
- Identity: D^(l)(I) == I
- Edge cases: theta=0, theta=pi, theta=2*pi
- Cross-validation: compare Euler-angle result with matrix exponential result for random rotations at l=0,1,2,3
- Gradient check

### Step 4: `cg_coefficients.py` — Clebsch-Gordan coefficients

**Approach: Recursive (ladder operator) method** — numerically stable for all practical L values, simpler than Racah formula.

Algorithm:
1. Start from the "highest weight" state |l1,l1⟩⊗|l2,l2⟩ → |l1+l2, l1+l2⟩ (coefficient = 1)
2. Apply lowering operators J_- to generate all CG coefficients for l = l1+l2
3. Use orthogonality to find the starting coefficient for l = l1+l2-1
4. Repeat lowering for each l down to |l1-l2|

**Critical: Compute in float64, then cast to working precision.** This prevents accumulation of rounding errors in the recurrence, especially for higher L values.

- `clebsch_gordan(l1, l2, l)`: Compute CG coefficient matrix C^{l1,l2}_{l} of shape `(2l1+1, 2l2+1, 2l+1)`
  - Precompute and cache as module-level dict (CG coefficients are universal constants)
  - Store as buffers when used inside nn.Modules
- `cg_matrix(l1, l2)`: Full change-of-basis matrix from tensor product to direct sum, shape `((2l1+1)(2l2+1), sum_{l=|l1-l2|}^{l1+l2} (2l+1))`
- Verify: CG matrix is orthogonal (unitary change of basis)

**Tests (test_cg_coefficients.py):**
- Known values: CG(1,1→0) gives dot product coefficients
- Known values: CG(1,1→1) gives cross product coefficients
- Known values: CG(1,1→2) gives traceless symmetric tensor coefficients
- Orthogonality of CG matrix
- Selection rule: C^{l1 m1, l2 m2}_{l m} = 0 unless m = m1 + m2
- Triangle inequality: l ranges from |l1-l2| to l1+l2
- Symmetry relations
- Cross-validate against scipy.special (if available) for l1,l2 ≤ 3

### Step 5: `cg_tensor_product.py` — Learnable CG tensor product (nn.Module)
- `CGTensorProduct(irreps_in1, irreps_in2, irreps_out, path_selection='full')`:
  - `irreps_in1`, `irreps_in2`: IrrepStructure tuples defining input types
  - `irreps_out`: IrrepStructure tuple defining output types
  - `path_selection`: 'full' (all valid couplings) or list of (l1, l2, l_out) tuples
  - Learnable parameters: path weights w_{l1,l2,l} of shape `(n_out_l, n_in1_l1, n_in2_l2)` for each valid path
  - Forward: apply CG coefficients (fixed buffers) with path weights (learned) to produce output
- Precompute and store CG coefficients as buffers (not parameters), computed in float64 then cast
- `forward(x1, x2)`: x1 shape `(batch, total_dim_1)`, x2 shape `(batch, total_dim_2)` → output `(batch, total_dim_out)`
- Use `IrrepStructure.unpack_features()` to slice inputs, `IrrepStructure.pack_features()` for outputs

**Tests (test_cg_tensor_product.py):**
- Equivariance: TP(D(R)x1, D(R)x2) == D(R) TP(x1, x2) for each output type
- Two vectors (l=1) tensor product yields scalar (dot) + vector (cross) + l=2
- Gradient check
- Path selection: sparse paths produce correct subset of outputs

### Step 6: `equivariant_linear.py` — Block-diagonal equivariant linear (nn.Module)
- `EquivariantLinear(irreps_in, irreps_out)`:
  - Validate compatibility: `irreps_in.validate_compatible(irreps_out)` — output l-values must be a subset of input l-values (cannot create angular momentum from nothing in a linear map; multiplicities can differ freely)
  - Parameters: one weight matrix W_l of shape `(n'_l, n_l)` per degree l
  - Optional bias for l=0 only (bias on l>0 breaks equivariance)
  - Forward: for each l, reshape features to `(batch, n_l, 2l+1)`, apply `einsum('ij,bmj->bmi', W_l, features_l)`, reshape back
- Input: `(batch, total_dim_in)` with known irrep structure
- Output: `(batch, total_dim_out)`

**Tests (test_equivariant_linear.py):**
- Equivariance: W(D(R)x) == D(R) W(x) for random W, R, x
- Parameter count matches sum_l(n'_l * n_l)
- l=0 bias works correctly
- Gradient check

### Step 7: `gated_nonlinearity.py` — Equivariant nonlinearity (nn.Module)
- `GatedNonlinearity(irreps, mode='gate')`:
  - `mode='norm'`: Norm-based — sigma(||f^l||) * f^l / (||f^l|| + eps)
  - `mode='gate'`: Gated — sigma(s_l) * f^l, where s_l are auxiliary scalars
    - For gate mode: use `irreps.with_gates()` to determine expected input structure
    - Input includes extra n_gate scalars (one per non-scalar type channel)
    - These gate scalars are consumed and not passed to output
  - l=0 features: apply pointwise SiLU
  - Configurable activation function (SiLU, GELU, sigmoid for gates)
  - eps=1e-8 for norm stability

**Tests (test_gated_nonlinearity.py):**
- Equivariance: sigma(D(R)x) == D(R) sigma(x) for both modes
- Zero-norm edge case: output is zero (not NaN)
- l=0 features pass through standard activation unchanged
- Gate mode: verify gate scalars are consumed correctly
- Gate mode: verify `with_gates()` produces correct input IrrepStructure
- Gradient check (including through norm computation)

### Step 8: `__init__.py` and `pyproject.toml`
- Export all modules from `__init__.py`
- `pyproject.toml` with dependencies: torch, numpy (test: pytest, scipy)

### Step 9: Integration tests and benchmarks
- `test_benchmarks.py`: Time CG tensor product for L_max=1,2,3,4,5 with batch_size=64
- End-to-end equivariance test: chain EquivariantLinear → GatedNonlinearity → CGTensorProduct and verify equivariance of the composition
- Cross-module test: verify SH transformation law Y_l^m(R^{-1} n) = sum_m' D^(l)_{m'm}(R) Y_l^{m'}(n) using WignerD (the test deferred from Step 2)
- Cross-validation: WignerD Euler-angle vs matrix-exponential comparison

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Associated Legendre recurrence instability at high L | Medium | High | Use stable recurrence with proper normalization; validate against scipy.special.lpmv |
| Small-d matrix recurrence instability near beta=0,pi | Low | Medium | Use Jacobi polynomial formulation or Taylor expansion near singularities; cross-validate with matrix_exp |
| CG coefficient recurrence errors | Medium | High | Compute in float64; cross-validate against scipy.special for l≤3; verify orthogonality of CG matrix |
| Real-to-complex basis conversion phase errors in WignerD | Medium | High | Cross-validate against matrix exponential approach; verify D^(1)(R) == R for standard rotations |
| Numerical precision at theta=0, pi | Medium | Medium | Taylor expansion near singularities; test explicitly |
| IrrepStructure API insufficient for Phase 2 | Low | Medium | API skeleton sprint (Step 0.5) validates against downstream signatures before implementation |
| High-L performance | Low | Low | Not critical for Phase 1; document scaling behavior in benchmarks |

## Verification Steps
1. After Step 0.5: verify API skeleton pseudotest runs (stubs only)
2. After each module: run its pytest file, confirm all tests pass
3. After all modules: run full `pytest tests/` suite including integration tests
4. Run `python -c "from se3_transformer import *"` to verify imports
5. Run benchmark suite and log results
6. Run the cross-module integration tests (SH transformation law, WignerD cross-validation)

---

## ADR

**Decision:** Build Phase 1 equivariant primitives library sequentially (Option A with API skeleton sprint), using Euler-angle Wigner D and recursive CG coefficients, with degree-first tensor layout.

**Drivers:**
1. Correctness is paramount — sequential build catches bugs at each layer
2. API skeleton sprint prevents IrrepStructure rework
3. Euler-angle Wigner D is the field standard for from-scratch implementations and has better computational complexity

**Alternatives considered:**
- Option B (all modules then all tests) — rejected: bug compounding risk too high for math-heavy library
- Matrix exponential for Wigner D — rejected as primary: harder to validate against textbook tables, O((2l+1)^3) vs O((2l+1)^2), requires complex-to-real generator conversion (common phase bug source). Note: the roadmap's mathematical presentation uses the matrix exponential approach (lines 194-203), and the spec references Lie algebra generators; we deviate from this for practical implementation reasons. Retained as cross-validation tool in tests.
- Racah formula for CG coefficients — rejected: factorial overflow at moderate L, more complex to implement, no advantage over recursive approach for practical use

**Why chosen:**
- Sequential + skeleton sprint provides maximum correctness guarantees with minimal rework risk
- Euler-angle approach is the standard in from-scratch equivariant NN implementations (MACE, NequIP) and has O((2l+1)^2) vs O((2l+1)^3) complexity
- Recursive CG is simpler, numerically stable, and sufficient for arbitrary L

**Consequences:**
- Slightly slower initial progress (skeleton sprint + sequential verification)
- Cross-validation tests add testing complexity but improve confidence
- Need to handle real-to-complex basis conversion carefully in Wigner D

**Follow-ups:**
- Phase 2 will consume this library for equivariant attention — verify IrrepStructure API is sufficient
- Performance optimization (sparse CG paths, eSCN-style SO(2) reduction) deferred to Phase 2/3
- Consider publishing as standalone package if quality is high

---

## Changelog

### Architect Review Revisions
1. **Added Step 0.5: API Skeleton Sprint** — validates IrrepStructure API against downstream module signatures before implementation
2. **Added Tensor Layout Convention** — mandated degree-first ordering with rationale
3. **Switched Wigner D from matrix exponential to Euler-angle small-d approach** — standard in from-scratch implementations, better complexity. Matrix exp retained as cross-validation in tests.
4. **Chose recursive (ladder operator) CG approach explicitly** — removed Racah formula option, specified float64 computation with cast-down
5. **Expanded IrrepStructure API** — added `__add__`, `with_gates()`, `validate_compatible()`, `pack_features()`, `unpack_features()`
6. **Resolved SH cross-test dependency** — marked transformation law test as skip until WignerD available, moved to integration tests in Step 9

### Critic Review Revisions
7. **Fixed WignerD ADR rationale** — corrected misleading roadmap citation; honestly acknowledges deviation from roadmap's mathematical presentation (matrix exponential) with proper justification
8. **Added Condon-Shortley phase convention** — mandated as MANDATORY convention across all modules to prevent silent equivariance-breaking bugs
9. **Added m-ordering convention** — mandated m = -l to +l (ascending) as MANDATORY convention
10. **Clarified real-to-complex basis conversion** — specified Interpretation A (compute in complex basis, convert via unitary U matrix) with reference to Varshalovich Ch. 5
11. **Fixed EquivariantLinear compatibility check** — output l-values must be subset of input l-values (not same set)
12. **Specified conftest.py fixtures** — listed concrete fixture names and semantics
13. **Clarified equivariance test strategy** — 100 batched rotations per test, not 100 separate tests
