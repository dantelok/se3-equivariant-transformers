# Chapter 6: Equivariance in Neural Networks — The Core Idea of This Project

## 6.1 What Is Equivariance?

Let's start with the most important definition in this entire project.

A function $f: X \to Y$ is **equivariant** with respect to a group $G$ if:

$$f(g \cdot x) = g \cdot f(x) \quad \text{for all } g \in G, \; x \in X$$

In words: **transforming the input and THEN applying the function gives the same result as applying the function and THEN transforming the output.**

### Visual Diagram

```
   Input x  ----f---->  Output f(x)
     |                      |
     | rotate by R          | rotate by R
     v                      v
   R·x      ----f---->  R·f(x)    ← MUST be equal!
```

If this diagram "commutes" (both paths give the same answer), $f$ is equivariant.

### Equivariance vs. Invariance

These are related but DIFFERENT:

- **Equivariant**: Output transforms WITH the input. "Rotate input → output rotates too."
- **Invariant**: Output DOESN'T CHANGE when input transforms. "Rotate input → output stays the same."

Invariance is a special case of equivariance where the group acts trivially on the output (type-0 representation).

### Examples

| Function | Equivariant? | Invariant? |
|----------|-------------|------------|
| Predict 3D point cloud from images | Equivariant (rotate scene → point cloud rotates) | No |
| Predict camera rotation from images | Equivariant (rotate scene → predicted rotation changes) | No |
| Predict depth from images | Invariant under rotation (depth doesn't change) | Yes |
| Classify an object from images | Invariant (a chair is a chair regardless of angle) | Yes |

---

## 6.2 Why Current Networks Are NOT Equivariant

### Standard Neural Networks

A standard MLP or transformer processes features as plain vectors of numbers:

$$\mathbf{h} = \sigma(W\mathbf{x} + b)$$

If you rotate the input $\mathbf{x} \to R\mathbf{x}$:

$$\sigma(WR\mathbf{x} + b) \neq R \cdot \sigma(W\mathbf{x} + b) \quad \text{(in general)}$$

The problem is that $W$ is an arbitrary matrix with no geometric structure. It doesn't "know" that $\mathbf{x}$ represents something geometric.

### How Current Models Cope: Data Augmentation

Current 3D reconstruction models (MapAnything, DA3, VGGT) deal with this by:
1. Training on MANY randomly rotated versions of each scene
2. Hoping the network learns approximate equivariance from the data

This "works" but has real costs:
- Need MORE data (many rotations of each scene)
- Need MORE training time
- The equivariance is APPROXIMATE, not exact
- May fail on unusual rotations not seen during training

### The Equivariant Approach: Build It Into the Architecture

Instead of hoping the network learns equivariance, we GUARANTEE it by using:
- Steerable features (from Chapter 3)
- CG tensor products (from Chapter 5)
- Equivariant linear layers (constrained by Schur's lemma)
- Equivariant nonlinearities (norm-based or gated)

---

## 6.3 Building Blocks of an Equivariant Network

### Block 1: Equivariant Linear Layer

From Schur's lemma (Chapter 3), an equivariant linear layer is block-diagonal:

$$W\mathbf{f} = \bigoplus_\ell W_\ell \mathbf{f}^\ell$$

where $W_\ell \in \mathbb{R}^{n'_\ell \times n_\ell}$ acts on the multiplicity dimension. Different types are processed independently.

**Think of it this way**: It's like having separate linear layers for scalars, vectors, and quadrupoles, but they all run in parallel.

### Block 2: Equivariant Nonlinearity

This is tricky! A standard ReLU applied to a vector breaks equivariance:

$$\text{ReLU}(R\mathbf{v}) \neq R \cdot \text{ReLU}(\mathbf{v}) \quad \text{(for general } R, \mathbf{v}\text{)}$$

Why? Because ReLU zeros out negative components, but "negative" depends on the coordinate system — rotate the coordinates and different components become negative!

**Solution 1: Gated nonlinearity**

Use a scalar (type-0) feature as a "gate" for each higher-type feature:

$$\tilde{\mathbf{f}}^\ell = \sigma(s_\ell) \cdot \mathbf{f}^\ell \quad \text{for } \ell > 0$$

where $s_\ell$ is a scalar computed by the network and $\sigma$ is any standard nonlinearity (like sigmoid or SiLU).

This is equivariant because:
- $s_\ell$ is a scalar → doesn't change under rotation
- $\sigma(s_\ell)$ is a scalar → doesn't change
- Multiplying $\mathbf{f}^\ell$ by a scalar preserves its type

For type-0 features, just apply the nonlinearity directly: $\sigma(\mathbf{f}^0)$.

**Solution 2: Norm-based activation**

Compute the norm $\|\mathbf{f}^\ell\|$ (which is rotation-invariant), apply a nonlinearity to it, and rescale:

$$\tilde{\mathbf{f}}^\ell = \sigma(\|\mathbf{f}^\ell\|) \cdot \frac{\mathbf{f}^\ell}{\|\mathbf{f}^\ell\| + \epsilon}$$

This preserves the DIRECTION of the feature while modifying its MAGNITUDE in a rotation-invariant way.

### Block 3: CG Tensor Product Layer

From Chapter 5: the CG tensor product with learnable path weights is the way to create nonlinear interactions between features while maintaining equivariance.

### Block 4: Equivariant Layer Normalization

Standard LayerNorm subtracts the mean and divides by the standard deviation. For vectors ($\ell > 0$), subtracting a mean doesn't make geometric sense.

**Solution**: Normalize by the total norm (an invariant quantity):

$$\tilde{\mathbf{f}}^\ell = \frac{\mathbf{f}^\ell}{\text{RMS}(\|\mathbf{f}^\ell_c\|) + \epsilon} \cdot \gamma_\ell$$

where $\gamma_\ell$ is a learnable scalar per type.

---

## 6.4 The Equivariant Attention Mechanism

Now we get to the heart of this project: making the transformer's attention mechanism equivariant.

### Standard Attention (Review)

In a standard transformer, attention works as:

$$\text{Attention}(\mathbf{x}) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

where $Q = XW_Q$, $K = XW_K$, $V = XW_V$.

### The Two Parts of Equivariant Attention

We split attention into two conceptually different parts:

**Part 1: Attention Weights (INVARIANT)**

The attention weights $\alpha_{ij}$ (how much token $i$ attends to token $j$) must be **rotation-invariant** — they shouldn't change when we rotate the scene.

Why? Because "how much two patches are related" is an intrinsic property of the scene, not of the coordinate system.

How to compute invariant weights from type-$\ell$ features:
- Use the type-0 (scalar) features directly — they're already invariant
- Compute dot products of same-type features: $(\mathbf{f}_i^\ell)^T \mathbf{f}_j^\ell$ — invariant because $D^{(\ell)}$ is orthogonal
- Use the type-0 component of CG products

$$\alpha_{ij} = \text{softmax}_j\left(\frac{1}{\sqrt{d}} \sum_\ell \sum_c (W_Q^\ell \mathbf{f}_i^\ell)_c^T (W_K^\ell \mathbf{f}_j^\ell)_c \right)$$

**Part 2: Value Aggregation (EQUIVARIANT)**

The values are aggregated as a weighted sum:

$$\mathbf{o}_i^\ell = \sum_j \alpha_{ij} (W_V^\ell \mathbf{f}_j^\ell)$$

This is equivariant because:
- $\alpha_{ij}$ is a scalar (invariant) — can be pulled out
- $W_V^\ell$ is an equivariant linear layer
- A weighted sum of type-$\ell$ features is still type-$\ell$

$$\sum_j \alpha_{ij} D^{(\ell)}(R) (W_V^\ell \mathbf{f}_j^\ell) = D^{(\ell)}(R) \sum_j \alpha_{ij} (W_V^\ell \mathbf{f}_j^\ell)$$

The Wigner D-matrix factors out of the sum!

---

## 6.5 The Hybrid Architecture: Practical Engineering

Here's the pragmatic architecture this project proposes:

```
Input Images
     ↓
[DINOv2 Backbone] ← Frozen, NOT equivariant (but powerful)
     ↓
Scalar features (type-0 only)
     ↓
[Geometric Lifting Module] ← Uses ray directions to create type-1, type-2 features
     ↓
Steerable features (type-0, type-1, type-2)
     ↓
[Equivariant Transformer] ← OUR CONTRIBUTION (K layers of equivariant attention)
     ↓
Steerable features
     ↓
[Equivariant Prediction Heads]
  ├── Depth (type-0 → scalar output, invariant)
  ├── Ray directions (type-1 → vector output, equivariant)
  └── Camera pose (type-0 → rotation via geodesic loss)
```

### The Lifting Module: From Scalars to Geometry

The key challenge: DINOv2 outputs plain scalar features. How do we inject geometric structure?

**Answer**: Use the ray direction $\hat{\mathbf{d}}_i \in S^2$ at each patch as geometric context:

$$\mathbf{f}_i^\ell = (W_\ell \mathbf{f}_i^{(0)}) \otimes Y_\ell(\hat{\mathbf{d}}_i)$$

This takes the scalar features from DINOv2, projects them via a learned matrix $W_\ell$, and multiplies by the spherical harmonics of the ray direction. The result is a type-$\ell$ steerable feature that transforms correctly because $Y_\ell$ transforms as a type-$\ell$ irrep.

---

## 6.6 Why Equivariance Is Worth the Effort

### Benefit 1: Sample Efficiency

An equivariant network automatically knows that rotated scenes should give rotated outputs. It doesn't need to learn this from data. This means:
- Less training data needed
- Especially powerful in **low-data regimes**

### Benefit 2: Exact Guarantees

No matter how extreme the rotation, the network's prediction transforms correctly. Standard networks trained with augmentation might fail on unusual rotations far from the training distribution.

### Benefit 3: Better Loss Functions

With the Lie group structure, we can use geometrically correct loss functions (geodesic distance on SO(3)) instead of ad-hoc distances in Euclidean space.

### Benefit 4: Interpretable Features

Type-$\ell$ features have clear geometric meaning:
- Type-0 at a patch: "how important is this patch?" (invariant semantic content)
- Type-1 at a patch: "what direction is associated with this patch?" (surface normal, ray direction)
- Type-2 at a patch: "what's the local curvature/shape?" (surface geometry)

### The Cost

Equivariant operations are more expensive (roughly 2-3x for the transformer layers). But the DINOv2 backbone (which is frozen and not equivariant) accounts for most of the compute, so the end-to-end overhead is 30-50%.

---

## 6.7 A Beautiful Equation: The Equivariance Test

During development, you can VERIFY equivariance numerically:

1. Pick a random rotation $R$
2. Pick a random input $\mathbf{f}$
3. Compute $f(D(R) \mathbf{f})$ — transform input, then apply network
4. Compute $D(R) f(\mathbf{f})$ — apply network, then transform output
5. Check: $\|f(D(R)\mathbf{f}) - D(R)f(\mathbf{f})\| < \epsilon$

If this passes for many random $R$ and $\mathbf{f}$, your network is equivariant. This is a powerful debugging tool — you can test equivariance without any training data!

---

## 6.8 Summary

| Concept | What It Does | Key Insight |
|---------|-------------|-------------|
| Equivariance | $f(g \cdot x) = g \cdot f(x)$ | Transform input = transform output |
| Equivariant linear layer | Block-diagonal by type | Schur's lemma constrains the weights |
| Gated nonlinearity | Scalar gates for higher types | Scalars are safe to activate; use them as switches |
| Equivariant attention (weights) | Inner products of same-type features → scalar | Invariant scores |
| Equivariant attention (values) | Weighted sum of type-$\ell$ features | $D^{(\ell)}$ factors out of the sum |
| Lifting module | DINOv2 scalars × spherical harmonics | Injects geometry from ray directions |
| Equivariance test | $\|f(D(R)\mathbf{f}) - D(R)f(\mathbf{f})\| < \epsilon$ | Numerical verification without labels |

**Key takeaway**: By using steerable features, CG products, and invariant attention weights, we build a transformer that automatically respects 3D rotation symmetry. The architecture guarantees equivariance — we don't hope the network learns it from data.

**Next**: A gentle introduction to fiber bundles, for the more advanced parts of the project.
