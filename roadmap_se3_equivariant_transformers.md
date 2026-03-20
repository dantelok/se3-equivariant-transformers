# Project Roadmap: SE(3)-Equivariant Transformers for 3D Reconstruction

## Table of Contents

1. [Project Overview and Motivation](#1-project-overview-and-motivation)
2. [Mathematical Prerequisites](#2-mathematical-prerequisites)
3. [Phase 1: Equivariant Primitives](#3-phase-1-foundations--building-equivariant-primitives)
4. [Phase 2: SE(3)-Equivariant Attention](#4-phase-2-se3-equivariant-attention-mechanism-design)
5. [Phase 3: Architecture Integration](#5-phase-3-architecture-design--integrating-into-multi-view-transformers)
6. [Phase 4: Lie Group Loss Functions](#6-phase-4-lie-group-loss-functions)
7. [Phase 5: Gauge-Equivariant Ray Prediction](#7-phase-5-gauge-equivariant-ray-prediction)
8. [Phase 6: Training Strategy](#8-phase-6-training-strategy)
9. [Phase 7: Evaluation and Benchmarks](#9-phase-7-evaluation-and-benchmarks)
10. [Timeline with Milestones](#10-timeline-with-milestones)
11. [Key Risks and Mitigations](#11-key-risks-and-mitigations)
12. [Essential Reading List](#12-essential-reading-list)

---

## 1. Project Overview and Motivation

### 1.1 The Problem

State-of-the-art feed-forward 3D reconstruction models -- MapAnything, Depth Anything 3 (DA3), VGGT, D4RT -- have converged on a common paradigm: encode multi-view images with a vision transformer (typically DINOv2), fuse information via cross-view attention, and decode dense geometric predictions (depth maps, ray maps, point maps, camera poses). These models treat 3D reconstruction as a regression problem in Euclidean space.

This is fundamentally mismatched with the structure of the problem. The outputs of 3D reconstruction live on **non-Euclidean spaces**:

- Camera rotations live on $\mathrm{SO}(3)$, a compact 3-dimensional Lie group.
- Camera poses live on $\mathrm{SE}(3) = \mathrm{SO}(3) \ltimes \mathbb{R}^3$, a 6-dimensional Lie group.
- Ray directions live on $S^2$, a homogeneous space of $\mathrm{SO}(3)$.
- The reconstruction problem itself possesses $\mathrm{SE}(3)$ symmetry: if the entire scene (cameras + geometry) is rigidly transformed, the reconstruction should transform accordingly.

### 1.2 Why Equivariance Matters

**Definition.** A function $f: X \to Y$ is **equivariant** with respect to a group $G$ acting on $X$ (via $\rho_X$) and $Y$ (via $\rho_Y$) if for all $g \in G$:

$$f(\rho_X(g) \cdot x) = \rho_Y(g) \cdot f(x).$$

For 3D reconstruction, the relevant symmetry is $\mathrm{SE}(3)$: if we rigidly transform all input camera poses by $g = (R, t) \in \mathrm{SE}(3)$, the predicted 3D point cloud should transform by the same $g$. Current models lack this guarantee and must learn approximate equivariance from data augmentation alone. This leads to three concrete problems:

1. **Sample inefficiency**: The model must see many rotated versions of each scene to learn that rotation commutes with reconstruction. An equivariant architecture gets this for free.

2. **Inconsistent predictions under rotation**: Given views $\{I_1, \ldots, I_N\}$, the predicted point cloud $\hat{P}$ and the point cloud $\hat{P}'$ predicted from images captured after rotating the scene by $R$ are not guaranteed to satisfy $\hat{P}' = R\hat{P} + t$. In MapAnything, the factored representation $(R_i, \hat{D}_i, Q_i, \tilde{T}_i, m)$ is predicted independently of any global reference frame guarantee; in DA3, the ray map $\mathbf{M} \in \mathbb{R}^{H \times W \times 6}$ is regressed without structural constraints ensuring that rotating the world rotates the predicted rays.

3. **Ad-hoc loss functions on Lie groups**: MapAnything uses $\mathcal{L}_{\mathrm{rot}} = \sum_i \min(\|\hat{Q}_i - Q_i\|, \|-\hat{Q}_i - Q_i\|)$ for quaternion supervision. This is a chordal distance in $\mathbb{R}^4$ on the double cover $\mathrm{SU}(2)$, not the geodesic distance on $\mathrm{SO}(3)$. The distinction matters: chordal distance distorts the geometry of the rotation manifold, weighting small rotations differently from large ones.

### 1.3 The Vision

Build an **SE(3)-equivariant multi-view transformer** that:
- Processes multi-view images through equivariant attention layers where tokens carry irreducible representations of $\mathrm{SO}(3)$.
- Predicts ray maps, depth maps, and camera poses in a manner that is **provably equivariant** under rigid transformations of the scene.
- Uses geometrically correct loss functions defined via geodesic distances on $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$.
- Can be integrated into the MapAnything/DA3 paradigm as a drop-in replacement for standard attention, preserving compatibility with DINOv2 backbones and DPT heads.

---

## 2. Mathematical Prerequisites

This section provides a self-contained treatment of the mathematics needed. The reader should be comfortable with linear algebra and basic group theory.

### 2.1 Lie Groups

**Definition.** A **Lie group** $G$ is a smooth manifold that is also a group, where the group operations (multiplication $\mu: G \times G \to G$ and inversion $\iota: G \to G$) are smooth maps.

**Key examples for this project:**

**$\mathrm{SO}(3)$**: The **special orthogonal group** in 3 dimensions.
$$\mathrm{SO}(3) = \{R \in \mathbb{R}^{3 \times 3} \mid R^\top R = I, \; \det(R) = 1\}.$$
This is a compact, connected, 3-dimensional Lie group. Topologically, $\mathrm{SO}(3) \cong \mathbb{RP}^3$ (real projective 3-space). Its universal cover is $\mathrm{SU}(2) \cong S^3$, the group of unit quaternions, with covering map $\pi: \mathrm{SU}(2) \to \mathrm{SO}(3)$ having kernel $\{+1, -1\}$. This double cover is precisely why the quaternion loss must include the $\min(\|Q - \hat{Q}\|, \|-Q - \hat{Q}\|)$ term -- antipodal quaternions map to the same rotation.

**$\mathrm{SE}(3)$**: The **special Euclidean group** in 3 dimensions.
$$\mathrm{SE}(3) = \mathrm{SO}(3) \ltimes \mathbb{R}^3 = \left\{ \begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix} \;\middle|\; R \in \mathrm{SO}(3),\; t \in \mathbb{R}^3 \right\}.$$
This is the group of rigid motions (rotations + translations) in 3D. It is a 6-dimensional Lie group. It is **not** compact (translations are unbounded) and is a **semidirect product**: the translation subgroup $\mathbb{R}^3$ is normal, but $\mathrm{SO}(3)$ acts on it by conjugation.

**$\mathrm{SU}(2)$**: The **special unitary group** in 2 dimensions.
$$\mathrm{SU}(2) = \left\{ \begin{pmatrix} \alpha & -\bar{\beta} \\ \beta & \bar{\alpha} \end{pmatrix} \;\middle|\; |\alpha|^2 + |\beta|^2 = 1 \right\} \cong S^3.$$
Elements can be parameterized as unit quaternions $q = a + bi + cj + dk$ with $|q| = 1$.

### 2.2 Lie Algebras

**Definition.** The **Lie algebra** $\mathfrak{g}$ of a Lie group $G$ is the tangent space at the identity $T_e G$, equipped with the Lie bracket $[\cdot, \cdot]: \mathfrak{g} \times \mathfrak{g} \to \mathfrak{g}$.

For matrix Lie groups, $\mathfrak{g}$ consists of matrices and the bracket is the commutator $[X, Y] = XY - YX$.

**$\mathfrak{so}(3)$**: The Lie algebra of $\mathrm{SO}(3)$ consists of $3 \times 3$ skew-symmetric matrices:
$$\mathfrak{so}(3) = \{X \in \mathbb{R}^{3 \times 3} \mid X^\top = -X\}.$$
This is a 3-dimensional vector space. The **hat map** $\hat{\cdot}: \mathbb{R}^3 \to \mathfrak{so}(3)$ provides an isomorphism:
$$\hat{\omega} = \begin{pmatrix} 0 & -\omega_3 & \omega_2 \\ \omega_3 & 0 & -\omega_1 \\ -\omega_2 & \omega_1 & 0 \end{pmatrix}, \quad \omega = (\omega_1, \omega_2, \omega_3)^\top \in \mathbb{R}^3.$$

The Lie bracket on $\mathfrak{so}(3)$ corresponds to the cross product on $\mathbb{R}^3$:
$$[\hat{\omega}_1, \hat{\omega}_2] = \widehat{\omega_1 \times \omega_2}.$$

**$\mathfrak{se}(3)$**: The Lie algebra of $\mathrm{SE}(3)$:
$$\mathfrak{se}(3) = \left\{ \begin{pmatrix} \hat{\omega} & v \\ 0 & 0 \end{pmatrix} \;\middle|\; \hat{\omega} \in \mathfrak{so}(3),\; v \in \mathbb{R}^3 \right\}.$$
This is 6-dimensional, parameterized by the **twist** $\xi = (\omega, v) \in \mathbb{R}^6$.

**The Exponential Map** $\exp: \mathfrak{g} \to G$ maps Lie algebra elements to group elements. For $\mathrm{SO}(3)$, this is the **Rodrigues formula**:
$$\exp(\hat{\omega}) = I + \frac{\sin\theta}{\theta}\hat{\omega} + \frac{1 - \cos\theta}{\theta^2}\hat{\omega}^2, \quad \theta = \|\omega\|.$$

The inverse map $\log: G \to \mathfrak{g}$ (defined locally near the identity) maps group elements back to the algebra. For $R \in \mathrm{SO}(3)$:
$$\theta = \arccos\!\left(\frac{\mathrm{tr}(R) - 1}{2}\right), \quad \log(R) = \frac{\theta}{2\sin\theta}(R - R^\top).$$

These maps are essential: the exponential map lets us parameterize rotations via unconstrained vectors in $\mathbb{R}^3$ (the Lie algebra), and the logarithmic map lets us compute distances on the group.

### 2.3 Representation Theory

**Definition.** A **representation** of a group $G$ on a vector space $V$ is a group homomorphism $\rho: G \to \mathrm{GL}(V)$. That is, $\rho(g_1 g_2) = \rho(g_1)\rho(g_2)$ for all $g_1, g_2 \in G$.

**Irreducible representations (irreps).** A representation is **irreducible** if $V$ has no proper $G$-invariant subspace. For $\mathrm{SO}(3)$, the irreps are indexed by non-negative integers $\ell = 0, 1, 2, \ldots$ and have dimension $2\ell + 1$. We denote the type-$\ell$ irrep as $D^{(\ell)}: \mathrm{SO}(3) \to \mathbb{R}^{(2\ell+1) \times (2\ell+1)}$.

- **$\ell = 0$**: The **trivial (scalar)** representation. $D^{(0)}(R) = 1$ for all $R$. Scalars are invariant under rotation.
- **$\ell = 1$**: The **standard (vector)** representation. $D^{(1)}(R) = R$, acting on $\mathbb{R}^3$. Vectors rotate with the standard rotation matrix.
- **$\ell = 2$**: A 5-dimensional representation acting on traceless symmetric $3 \times 3$ matrices (equivalently, quadrupole moments / rank-2 spherical harmonics).
- **General $\ell$**: Acts on the space of degree-$\ell$ spherical harmonics, which has dimension $2\ell + 1$.

**Wigner D-matrices.** The matrix entries of $D^{(\ell)}(R)$ in the spherical harmonics basis are the **Wigner D-matrices** $D^{(\ell)}_{m'm}(R)$, where $m', m \in \{-\ell, \ldots, \ell\}$. For a rotation parameterized by Euler angles $(\alpha, \beta, \gamma)$:

$$D^{(\ell)}_{m'm}(\alpha, \beta, \gamma) = e^{-im'\alpha} \, d^{(\ell)}_{m'm}(\beta) \, e^{-im\gamma}$$

where $d^{(\ell)}_{m'm}(\beta)$ is the **Wigner small-d matrix**. These are the fundamental building blocks: every equivariant linear map between irrep spaces can be expressed in terms of Wigner D-matrices.

**Steerable features.** A **steerable feature** (or geometric tensor) of type $\ell$ is a vector $\mathbf{f}^\ell \in \mathbb{R}^{2\ell+1}$ that transforms under rotation $R$ as:
$$\mathbf{f}^\ell \mapsto D^{(\ell)}(R) \, \mathbf{f}^\ell.$$

A general steerable feature is a direct sum of irreps:
$$\mathbf{f} = \bigoplus_{\ell=0}^{L} \mathbf{f}^\ell \in \mathbb{R}^{\sum_\ell (2\ell+1)},$$
transforming as $\mathbf{f} \mapsto \bigoplus_\ell D^{(\ell)}(R) \mathbf{f}^\ell$.

For example, a feature combining a scalar ($\ell=0$), a vector ($\ell=1$), and a symmetric traceless matrix ($\ell=2$) has dimension $1 + 3 + 5 = 9$.

### 2.4 Clebsch-Gordan Decomposition

**The tensor product problem.** Given two irreps $D^{(\ell_1)}$ and $D^{(\ell_2)}$, their tensor product $D^{(\ell_1)} \otimes D^{(\ell_2)}$ acts on $\mathbb{R}^{(2\ell_1+1)(2\ell_2+1)}$ but is generally **reducible**. The **Clebsch-Gordan decomposition** gives:

$$D^{(\ell_1)} \otimes D^{(\ell_2)} = \bigoplus_{\ell=|\ell_1 - \ell_2|}^{\ell_1 + \ell_2} D^{(\ell)}.$$

This is the angular momentum addition rule from quantum mechanics. The change-of-basis matrix is given by the **Clebsch-Gordan coefficients** $C^{\ell_1 m_1, \ell_2 m_2}_{\ell m}$:

$$(\mathbf{f}^{\ell_1} \otimes_{\mathrm{CG}} \mathbf{f}^{\ell_2})^{\ell}_m = \sum_{m_1, m_2} C^{\ell_1 m_1, \ell_2 m_2}_{\ell m} \, f^{\ell_1}_{m_1} \, f^{\ell_2}_{m_2}.$$

**Why this matters.** The CG decomposition is the **only** way to combine two steerable features into another steerable feature while maintaining equivariance. Any bilinear equivariant map $B: V_{\ell_1} \times V_{\ell_2} \to V_\ell$ between irrep spaces must be proportional to the CG projection onto the $\ell$-component. This is the mathematical engine behind equivariant neural networks: every "multiplication" of geometric features must be implemented as a CG tensor product.

**Concrete example.** Coupling two vectors ($\ell_1 = \ell_2 = 1$):
$$D^{(1)} \otimes D^{(1)} = D^{(0)} \oplus D^{(1)} \oplus D^{(2)}.$$
- The $\ell = 0$ component is the **dot product** $\mathbf{a} \cdot \mathbf{b}$ (a scalar invariant).
- The $\ell = 1$ component is the **cross product** $\mathbf{a} \times \mathbf{b}$ (a pseudovector).
- The $\ell = 2$ component is the **symmetric traceless outer product** $\frac{1}{2}(a_i b_j + a_j b_i) - \frac{1}{3}\delta_{ij}(\mathbf{a} \cdot \mathbf{b})$.

### 2.5 Fiber Bundles (Informal Overview)

**Intuition.** A **fiber bundle** is a space that locally looks like a product $B \times F$ (base space $B$, fiber $F$) but may have nontrivial global topology. Think of the Mobius strip: locally it looks like $\mathbb{R} \times \mathbb{R}$, but globally the fiber "twists."

**Definition.** A fiber bundle $(E, B, \pi, F)$ consists of:
- A **total space** $E$,
- A **base space** $B$,
- A **projection** $\pi: E \to B$ (a surjective submersion),
- A **typical fiber** $F$,
such that for every $b \in B$, there exists a neighborhood $U$ and a homeomorphism $\phi: \pi^{-1}(U) \to U \times F$ with $\mathrm{pr}_1 \circ \phi = \pi$.

**Relevance.** In the DA3 formulation, each pixel $\mathbf{p} = (u, v)$ has an associated ray direction $\mathbf{d} \in S^2$. The collection of all ray directions over all pixels forms a **section** of a fiber bundle $\pi: E \to \mathcal{I}$ where the base space $\mathcal{I}$ is the image domain and the fiber at each point is $S^2$. More precisely, the camera defines a **frame bundle** -- at each pixel, there is a local reference frame, and changing the camera orientation changes this frame. The ray map is a section of an $S^2$-bundle associated to this frame bundle.

**Principal bundles.** A **principal $G$-bundle** $P \to B$ is a fiber bundle where the fiber is the group $G$ itself, and $G$ acts freely and transitively on each fiber (by right multiplication). For our purposes, the **frame bundle** $\mathrm{FM}$ of a manifold $M$ is a principal $\mathrm{GL}(n)$-bundle (or $\mathrm{O}(n)$-bundle if $M$ is Riemannian).

**Associated bundles.** Given a principal $G$-bundle $P$ and a representation $\rho: G \to \mathrm{GL}(V)$, the **associated vector bundle** is $E = P \times_\rho V = (P \times V) / \sim$ where $(p \cdot g, v) \sim (p, \rho(g)v)$. Sections of $E$ are **equivariant functions** $f: P \to V$ satisfying $f(p \cdot g) = \rho(g^{-1})f(p)$. This is exactly the mathematical formalization of "steerable features": a steerable feature field of type $\ell$ is a section of the associated bundle $\mathrm{FM} \times_{D^{(\ell)}} \mathbb{R}^{2\ell+1}$.

---

## 3. Phase 1: Foundations -- Building Equivariant Primitives

**Goal**: Implement a library of $\mathrm{SO}(3)$-equivariant building blocks that will serve as the foundation for the equivariant transformer.

**Duration**: Weeks 1--6.

### 3.1 Spherical Harmonics Basis

The real spherical harmonics $Y_\ell^m: S^2 \to \mathbb{R}$ for $\ell \geq 0$, $m \in \{-\ell, \ldots, \ell\}$ form an orthonormal basis for $L^2(S^2)$. They are defined as:

$$Y_\ell^m(\theta, \phi) = \begin{cases} \sqrt{2} \, N_\ell^m \, P_\ell^m(\cos\theta) \, \cos(m\phi) & m > 0 \\ N_\ell^0 \, P_\ell^0(\cos\theta) & m = 0 \\ \sqrt{2} \, N_\ell^{|m|} \, P_\ell^{|m|}(\cos\theta) \, \sin(|m|\phi) & m < 0 \end{cases}$$

where $P_\ell^m$ are associated Legendre polynomials and $N_\ell^m = \sqrt{\frac{(2\ell+1)}{4\pi} \frac{(\ell - m)!}{(\ell + m)!}}$.

**Key property.** Under rotation $R$:
$$Y_\ell^m(R^{-1}\hat{n}) = \sum_{m'=-\ell}^{\ell} D^{(\ell)}_{m'm}(R) \, Y_\ell^{m'}(\hat{n}).$$

This is the defining property: spherical harmonics of degree $\ell$ form a basis for the type-$\ell$ irrep.

**Implementation.** Use the `e3nn` library (PyTorch) or implement from scratch:
1. Precompute $Y_\ell^m$ up to $\ell = L_{\max}$ (start with $L_{\max} = 3$; this gives irreps of dimension 1, 3, 5, 7 for a total of 16 channels per "geometric" feature).
2. Store spherical harmonics as dense tensors of shape `(num_points, (L_max+1)^2)`.
3. Implement efficient batched evaluation $Y_\ell^m(\hat{n})$ for unit vectors $\hat{n} \in S^2$.

### 3.2 Wigner D-Matrices

For a rotation $R \in \mathrm{SO}(3)$ parameterized by axis-angle $\omega = \theta \hat{n}$, the Wigner D-matrix can be computed via the Lie algebra representation. The generators of $\mathfrak{so}(3)$ in the type-$\ell$ irrep are the matrices $J_x^{(\ell)}, J_y^{(\ell)}, J_z^{(\ell)} \in \mathbb{R}^{(2\ell+1) \times (2\ell+1)}$ with entries:

$$(J_z^{(\ell)})_{m'm} = m \, \delta_{m'm}$$
$$(J_{\pm}^{(\ell)})_{m'm} = \sqrt{\ell(\ell+1) - m(m \pm 1)} \, \delta_{m', m \pm 1}$$

where $J_\pm = J_x \pm i J_y$. Then:

$$D^{(\ell)}(R) = \exp\!\Big(\theta \sum_{k} n_k \, \hat{J}_k^{(\ell)}\Big)$$

where $\hat{J}_k^{(\ell)}$ are the real-form generators (obtained from the complex $J$ matrices by a basis change to real spherical harmonics).

**Implementation guidance.**
- Use `e3nn.o3.wigner_D(l, alpha, beta, gamma)` for ZYZ Euler angle parameterization.
- For axis-angle: convert $\omega \to (\alpha, \beta, \gamma)$ via the rotation matrix $\to$ Euler angle decomposition.
- Precompute and cache $D^{(\ell)}(R)$ for a set of rotations used in data augmentation.
- Verify: $D^{(\ell)}(R_1 R_2) = D^{(\ell)}(R_1) D^{(\ell)}(R_2)$ (homomorphism property).
- Verify: $D^{(\ell)}(R)^{-1} = D^{(\ell)}(R)^\top$ (orthogonality, since $\mathrm{SO}(3)$ is compact and the real irreps are orthogonal).

### 3.3 Clebsch-Gordan Tensor Products

The CG tensor product is the fundamental nonlinearity-free bilinear operation. Implement:

$$\mathrm{TP}: \mathbb{R}^{2\ell_1+1} \times \mathbb{R}^{2\ell_2+1} \to \bigoplus_{\ell=|\ell_1-\ell_2|}^{\ell_1+\ell_2} \mathbb{R}^{2\ell+1}$$

$$ (\mathbf{u} \otimes_{\mathrm{CG}} \mathbf{v})^\ell_m = \sum_{m_1=-\ell_1}^{\ell_1} \sum_{m_2=-\ell_2}^{\ell_2} C^{\ell_1 m_1, \ell_2 m_2}_{\ell m} \, u_{m_1} \, v_{m_2}.$$

**Learnable tensor products.** In practice, we use **weighted** tensor products with learnable path weights $w_{\ell_1, \ell_2, \ell}$:

$$(\mathbf{u} \otimes_{w} \mathbf{v})^\ell_m = \sum_{\ell_1, \ell_2} w_{\ell_1, \ell_2, \ell} \sum_{m_1, m_2} C^{\ell_1 m_1, \ell_2 m_2}_{\ell m} \, u^{\ell_1}_{m_1} \, v^{\ell_2}_{m_2}.$$

The CG coefficients themselves are **fixed** (they encode the geometry); only the path weights $w$ are learned. This is the key insight from Tensor Field Networks and SE(3)-Transformers: the CG structure guarantees equivariance while the learnable weights provide expressivity.

**Computational cost.** The naive CG tensor product between features with maximum degree $L$ has cost $O(L^6)$ per pair (there are $O(L^2)$ input channels, $O(L^2)$ output channels, and each CG coupling involves $O(L^2)$ terms). Optimizations:
- **Sparse paths**: Only couple $(\ell_1, \ell_2) \to \ell$ for selected paths, not all valid ones.
- **Gaunt coefficients**: For efficiency, express CG products in terms of Gaunt integrals $\int Y_{\ell_1}^{m_1} Y_{\ell_2}^{m_2} Y_\ell^m \, d\Omega$, which are related to CG coefficients by known factors.
- Use `e3nn.o3.FullyConnectedTensorProduct` or `e3nn.o3.TensorProduct` with specified path selection.

### 3.4 Equivariant Linear Layers

**Schur's lemma** dictates the form of equivariant linear maps. For irreps $\ell_1, \ell_2$:

$$\mathrm{Hom}_G(V_{\ell_1}, V_{\ell_2}) = \begin{cases} \mathbb{R} \cdot I_{2\ell+1} & \text{if } \ell_1 = \ell_2 = \ell \\ 0 & \text{if } \ell_1 \neq \ell_2 \end{cases}$$

**Consequence.** An equivariant linear map $W: \bigoplus_\ell V_\ell^{n_\ell} \to \bigoplus_\ell V_\ell^{n'_\ell}$ is **block-diagonal** in the irrep index $\ell$:

$$W = \bigoplus_\ell W_\ell, \quad W_\ell \in \mathbb{R}^{n'_\ell \times n_\ell},$$

where $W_\ell$ acts on the **multiplicity** dimension (how many copies of each irrep there are), not the irrep indices $m$. This means an equivariant linear layer from $n_\ell$ copies of type $\ell$ to $n'_\ell$ copies is simply a learned $n'_\ell \times n_\ell$ matrix, applied identically to each of the $2\ell+1$ components.

**Parameter count.** If the input has irrep structure $(n_0, n_1, \ldots, n_L)$ (i.e., $n_\ell$ copies of type $\ell$) and the output has $(n'_0, n'_1, \ldots, n'_L)$, the total parameter count is $\sum_\ell n'_\ell \cdot n_\ell$, independent of $2\ell+1$.

### 3.5 Equivariant Nonlinearities

Pointwise nonlinearities like ReLU break equivariance for $\ell > 0$ features (they are not $\mathrm{SO}(3)$-equivariant on vectors). Two standard solutions:

**Norm-based activation (Gate mechanism).** For each type-$\ell$ feature $\mathbf{f}^\ell$, compute its norm $\|\mathbf{f}^\ell\|$ (a scalar invariant), apply a nonlinearity $\sigma$ to it, and rescale:

$$\tilde{\mathbf{f}}^\ell = \sigma(\|\mathbf{f}^\ell\|) \cdot \frac{\mathbf{f}^\ell}{\|\mathbf{f}^\ell\| + \epsilon}.$$

**Gated nonlinearity.** Use auxiliary scalar features $s_\ell$ (type-$\ell = 0$) as gates:

$$\tilde{\mathbf{f}}^\ell = \sigma(s_\ell) \cdot \mathbf{f}^\ell, \quad \ell > 0.$$

For $\ell = 0$ features, apply standard pointwise nonlinearities (SiLU, GELU, etc.) since scalars are invariant.

### 3.6 Implementation Deliverables for Phase 1

1. **`SphericalHarmonics` module**: Evaluates $Y_\ell^m(\hat{n})$ for batches of unit vectors.
2. **`WignerD` module**: Computes $D^{(\ell)}(R)$ from rotation matrices or quaternions.
3. **`CGTensorProduct` module**: Implements learnable CG tensor products with configurable path selection.
4. **`EquivariantLinear` module**: Block-diagonal linear layer respecting irrep structure.
5. **`GatedNonlinearity` module**: Norm-based or gate-based equivariant nonlinearities.
6. **Verification tests**: For each module, verify equivariance numerically:
   - Generate random rotation $R$, random input $\mathbf{f}$.
   - Check $\|f(D(R) \mathbf{f}) - D(R) f(\mathbf{f})\| < \epsilon$ for equivariant layers.
   - Check $\|f(D(R) \mathbf{f}) - f(\mathbf{f})\| < \epsilon$ for invariant outputs.

---

## 4. Phase 2: SE(3)-Equivariant Attention Mechanism Design

**Goal**: Design and implement an attention mechanism where queries, keys, and values carry irreducible representations of $\mathrm{SO}(3)$, and the attention operation is equivariant under joint rotation of all inputs.

**Duration**: Weeks 7--14.

### 4.1 The Problem with Standard Attention

Standard multi-head attention operates on tokens $\mathbf{x}_i \in \mathbb{R}^d$:

$$\mathrm{Attn}(\mathbf{x}) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V, \quad Q = XW_Q,\; K = XW_K,\; V = XW_V.$$

This is **permutation-equivariant** (equivariant to reordering of tokens) but has no $\mathrm{SO}(3)$ structure. If tokens carry geometric information (e.g., 3D positions, directions), rotating the scene changes the token values, and the attention weights change in an uncontrolled way.

### 4.2 Equivariant Attention: General Framework

**Token structure.** Each token $i$ carries:
- **Steerable features**: $\mathbf{f}_i = \bigoplus_{\ell=0}^{L} \mathbf{f}_i^\ell$, where $\mathbf{f}_i^\ell \in \mathbb{R}^{n_\ell \times (2\ell+1)}$ ($n_\ell$ channels of type $\ell$).
- **Position**: $\mathbf{x}_i \in \mathbb{R}^3$ (optional, for position-dependent attention).

Under rotation $R$, the features transform as:
$$\mathbf{f}_i^\ell \mapsto \mathbf{f}_i^\ell \cdot D^{(\ell)}(R)^\top \quad (\text{each of the } n_\ell \text{ channels rotated}).$$

**Equivariant attention decomposition.** We decompose attention into two parts:

1. **Invariant attention weights** $\alpha_{ij} \in \mathbb{R}$ (scalar, invariant under $\mathrm{SO}(3)$).
2. **Equivariant value aggregation** (the weighted sum preserves the transformation law).

### 4.3 Invariant Attention Weights

The attention weights must be **SO(3)-invariant**: $\alpha_{ij}$ should not change when the entire scene is rotated. This means the query-key interaction must be constructed from invariants.

**Method 1: Invariant inner product.** For type-$\ell$ features, the natural $\mathrm{SO}(3)$-invariant inner product is:

$$\langle \mathbf{f}_i^\ell, \mathbf{f}_j^\ell \rangle_{\mathrm{inv}} = \sum_{m=-\ell}^{\ell} (f_i^\ell)_m \cdot (f_j^\ell)_m = (\mathbf{f}_i^\ell)^\top \mathbf{f}_j^\ell.$$

This is invariant because:
$$\langle D^{(\ell)}(R)\mathbf{f}_i^\ell, D^{(\ell)}(R)\mathbf{f}_j^\ell \rangle = (\mathbf{f}_i^\ell)^\top D^{(\ell)}(R)^\top D^{(\ell)}(R) \mathbf{f}_j^\ell = (\mathbf{f}_i^\ell)^\top \mathbf{f}_j^\ell$$

since $D^{(\ell)}(R)$ is orthogonal.

**Method 2: Norm-based attention.** Use norms $\|\mathbf{f}_i^\ell\|$ as scalar features for attention computation. More generally, any function of the invariant inner products and norms can be used.

**Method 3: CG-contracted invariants.** Compute the $\ell = 0$ (scalar) component of the CG tensor product $\mathbf{f}_i \otimes_{\mathrm{CG}} \mathbf{f}_j$. For two type-$\ell$ features, the scalar component of their tensor product is (up to normalization) their inner product. For mixed types, we get additional invariants.

**Full invariant attention score.** Combine invariants from all irrep types:

$$\alpha_{ij} = \mathrm{softmax}_j\!\left(\frac{1}{\sqrt{d_{\mathrm{inv}}}} \sum_{\ell=0}^{L} \sum_{c=1}^{n_\ell^Q} (W_Q^\ell \mathbf{f}_i^\ell)_c^\top \cdot (W_K^\ell \mathbf{f}_j^\ell)_c \right)$$

where $W_Q^\ell, W_K^\ell \in \mathbb{R}^{n_\ell^Q \times n_\ell}$ are the equivariant linear projections (acting on the multiplicity index, not the $m$ index), and the inner product is over the $m$ index. The normalizer $d_{\mathrm{inv}} = \sum_\ell n_\ell^Q (2\ell+1)$.

### 4.4 Equivariant Value Aggregation

The values must be aggregated such that the output transforms correctly. Two approaches:

**Approach A: Direct weighted sum (simple but limited).**

$$\mathbf{o}_i^\ell = \sum_j \alpha_{ij} \cdot (W_V^\ell \mathbf{f}_j^\ell)$$

where $W_V^\ell$ is an equivariant linear projection. This is equivariant because:
$$\sum_j \alpha_{ij} D^{(\ell)}(R) (W_V^\ell \mathbf{f}_j^\ell) = D^{(\ell)}(R) \sum_j \alpha_{ij} (W_V^\ell \mathbf{f}_j^\ell)$$

since $\alpha_{ij}$ is invariant and the Wigner matrix can be pulled out of the sum. This preserves type: input type $\ell$ maps to output type $\ell$.

**Approach B: CG-coupled value aggregation (more expressive).**

Allow the attention to **mix** types via CG tensor products. The value for token $j$ is coupled with a learned "filter" feature $\mathbf{w}_{ij}$ (which may depend on the relative position or other invariant quantities):

$$\mathbf{o}_i^\ell = \sum_j \alpha_{ij} \sum_{\ell_1, \ell_2: |\ell_1-\ell_2| \leq \ell \leq \ell_1+\ell_2} w_{\ell_1,\ell_2,\ell} \cdot (\mathbf{f}_j^{\ell_1} \otimes_{\mathrm{CG}} \mathbf{w}_{ij}^{\ell_2})^\ell.$$

Here $\mathbf{w}_{ij}^{\ell_2}$ is a **steerable filter** that can depend on the relative geometry between tokens $i$ and $j$. If tokens have 3D positions, a natural choice is:

$$\mathbf{w}_{ij}^{\ell} = \phi_\ell(\|\mathbf{x}_i - \mathbf{x}_j\|) \cdot Y_\ell(\widehat{\mathbf{x}_i - \mathbf{x}_j})$$

where $\phi_\ell: \mathbb{R}_+ \to \mathbb{R}$ is a learned radial function and $Y_\ell(\hat{r})$ is the spherical harmonic embedding of the unit direction. This is the approach of SE(3)-Transformers (Fuchs et al., 2020).

### 4.5 Multi-Head Equivariant Attention

Extend to multiple heads by splitting along the multiplicity dimension:

$$\mathbf{f}_i^\ell = [\mathbf{f}_i^{\ell,1}; \ldots; \mathbf{f}_i^{\ell,H}], \quad \mathbf{f}_i^{\ell,h} \in \mathbb{R}^{(n_\ell/H) \times (2\ell+1)}.$$

Each head computes its own invariant attention weights $\alpha_{ij}^h$ and equivariant value aggregation, then results are concatenated along the multiplicity dimension. The split is along **multiplicity**, never along the $m$ index (which would break equivariance).

### 4.6 The SE(3)-Equivariant Attention Layer (Full Specification)

Putting it all together, one layer of equivariant attention for token $i$:

**Input**: $\mathbf{f}_i = \bigoplus_{\ell} \mathbf{f}_i^\ell$, optional position $\mathbf{x}_i \in \mathbb{R}^3$.

**Step 1 -- Invariant queries and keys.**
$$q_i = \mathrm{InvProject}(\mathbf{f}_i) \in \mathbb{R}^{d_k}, \quad k_j = \mathrm{InvProject}(\mathbf{f}_j) \in \mathbb{R}^{d_k}$$
where $\mathrm{InvProject}$ extracts scalar invariants: the type-$0$ features directly, plus norms $\|\mathbf{f}_i^\ell\|$ for $\ell > 0$, optionally augmented with pairwise invariants.

**Step 2 -- Attention weights.**
$$\alpha_{ij} = \frac{\exp(q_i^\top k_j / \sqrt{d_k})}{\sum_{j'} \exp(q_i^\top k_{j'} / \sqrt{d_k})}$$

**Step 3 -- Equivariant value projection.**
$$\mathbf{v}_j^\ell = W_V^\ell \mathbf{f}_j^\ell \quad (\text{equivariant linear on multiplicity})$$

**Step 4 -- Aggregation.**
$$\mathbf{o}_i^\ell = \sum_j \alpha_{ij} \, \mathbf{v}_j^\ell$$

**Step 5 -- Residual and normalization.**
$$\mathbf{f}_i^\ell \leftarrow \mathrm{EquivLayerNorm}(\mathbf{f}_i^\ell + W_O^\ell \, \mathbf{o}_i^\ell)$$

where $\mathrm{EquivLayerNorm}$ normalizes by the total norm $\sqrt{\sum_\ell \|\mathbf{f}_i^\ell\|^2}$ (an invariant).

**Step 6 -- Equivariant feedforward.**
$$\mathbf{f}_i \leftarrow \mathbf{f}_i + \mathrm{EquivMLP}(\mathbf{f}_i)$$

where $\mathrm{EquivMLP}$ consists of: equivariant linear $\to$ gated nonlinearity $\to$ equivariant linear, possibly with CG tensor products for cross-type interaction.

### 4.7 Equivariant Layer Normalization

Standard LayerNorm ($\mathbf{x} \mapsto (\mathbf{x} - \mu)/\sigma$) is not equivariant for $\ell > 0$ features (subtracting the mean of a vector field is not equivariant). Options:

**Option 1: Norm-based normalization.** For each type $\ell > 0$:
$$\tilde{\mathbf{f}}^\ell = \frac{\mathbf{f}^\ell}{\mathrm{RMS}(\{\|\mathbf{f}^{\ell}_c\| : c = 1, \ldots, n_\ell\}) + \epsilon} \cdot \gamma_\ell$$
where $\gamma_\ell$ is a learnable scalar per type.

**Option 2: Separate treatment.** Apply standard LayerNorm to type-$0$ features; apply norm-based normalization to $\ell > 0$ features.

---

## 5. Phase 3: Architecture Design -- Integrating into Multi-View Transformers

**Goal**: Replace the standard attention in a MapAnything/DA3-style architecture with equivariant attention, while preserving compatibility with pretrained DINOv2 features.

**Duration**: Weeks 15--24.

### 5.1 The Baseline Architecture (MapAnything/DA3)

**MapAnything architecture recap:**
1. DINOv2 ViT-L encodes each image into patch features $F_I \in \mathbb{R}^{N_{\mathrm{patches}} \times 1024}$.
2. Optional geometric inputs (rays, depth, pose) are encoded via shallow CNNs and MLPs into the same dimension, summed with image features.
3. A 24-layer alternating-attention transformer processes all $N$-view tokens.
4. A DPT head decodes per-view outputs: ray directions $R_i \in \mathbb{R}^{3 \times H \times W}$, depths $\hat{D}_i$, confidences $C_i$.
5. A pose head predicts quaternions $Q_i$ and translations $\tilde{T}_i$.

**DA3 architecture recap:**
1. DINOv2 backbone with $L_s$ within-view self-attention layers + $L_g$ cross-view self-attention layers.
2. Camera encoder $\mathcal{E}_c$ projects known camera parameters into camera tokens.
3. Dual-DPT head predicts depth maps and ray maps.
4. Camera head $\mathcal{D}_C$ predicts quaternion, FOV, and translation from camera tokens.

### 5.2 The Lifting Problem: From Scalar Features to Steerable Features

The DINOv2 backbone produces **scalar** (type-$0$) features. We need to "lift" these to steerable features carrying higher-order irreps. This is the critical design challenge.

**Strategy: Geometric Lifting Module.**

Given a patch token $\mathbf{f}_i^{(0)} \in \mathbb{R}^d$ (scalar features from DINOv2) and optional geometric context (ray direction $\hat{\mathbf{d}}_i \in S^2$, 3D position $\mathbf{x}_i \in \mathbb{R}^3$), construct steerable features:

$$\mathbf{f}_i = \bigoplus_{\ell=0}^{L} \mathbf{f}_i^\ell$$

**Method: Spherical harmonic expansion of geometric context.**

For each patch $i$ with associated ray direction $\hat{\mathbf{d}}_i \in S^2$:

$$\mathbf{f}_i^\ell = W_\ell \mathbf{f}_i^{(0)} \otimes Y_\ell(\hat{\mathbf{d}}_i) \in \mathbb{R}^{n_\ell \times (2\ell+1)}$$

where $W_\ell \in \mathbb{R}^{n_\ell \times d}$ is a learned projection and $\otimes$ is the outer product (each of the $n_\ell$ channels is a copy of $Y_\ell(\hat{\mathbf{d}}_i)$ scaled by the corresponding projected feature). This gives type-$\ell$ features that transform correctly because $Y_\ell(\hat{\mathbf{d}}_i)$ transforms as a type-$\ell$ irrep under rotation.

**Alternative: CG lifting.** Use the type-$1$ feature $\hat{\mathbf{d}}_i$ (a 3D unit vector) and iteratively build higher types via CG products:
- Type-$0$: $\mathbf{f}_i^{(0)}$ (from DINOv2).
- Type-$1$: $W_1 \mathbf{f}_i^{(0)} \cdot \hat{\mathbf{d}}_i$ (scalar features times the direction vector).
- Type-$2$: $(\hat{\mathbf{d}}_i \otimes_{\mathrm{CG}} \hat{\mathbf{d}}_i)^{(\ell=2)}$ times learned scalar weights from $\mathbf{f}_i^{(0)}$.
- And so on.

### 5.3 Hybrid Architecture: Scalar Backbone + Equivariant Head

**Pragmatic design.** Do not replace the entire DINOv2 backbone (which would lose pretraining benefits). Instead:

1. **Frozen DINOv2 backbone**: Produces scalar patch features $\{F_i\}_{i=1}^{N_{\mathrm{views}}}$.
2. **Geometric Lifting Module**: Lifts scalar features + geometric context to steerable features.
3. **Equivariant Multi-View Transformer** (our contribution): $K$ layers of SE(3)-equivariant attention operating on steerable tokens.
4. **Equivariant Prediction Heads**: Decode steerable features into geometric outputs.

This is analogous to how MapAnything uses a frozen DINOv2 encoder followed by a task-specific transformer and heads.

### 5.4 Token Design for Equivariant Processing

Each token in the equivariant transformer carries:

| Component | Type | Dimension | Transformation |
|-----------|------|-----------|----------------|
| Semantic features | $\ell = 0$ | $n_0$ scalars | Invariant |
| Ray/direction features | $\ell = 1$ | $n_1 \times 3$ | Rotate as vectors |
| Quadrupole features | $\ell = 2$ | $n_2 \times 5$ | Rotate as rank-2 tensors |
| (Optional) higher types | $\ell \leq L$ | $n_\ell \times (2\ell+1)$ | Rotate as type-$\ell$ |

**Recommended type allocation for initial experiments:**
- $n_0 = 128$ (scalar channels -- carry most semantic info)
- $n_1 = 32$ (vector channels -- carry directional info)
- $n_2 = 16$ (quadrupole channels -- carry curvature/orientation info)
- Total feature dimension: $128 \times 1 + 32 \times 3 + 16 \times 5 = 128 + 96 + 80 = 304$

### 5.5 Handling Cross-View vs. Within-View Attention

Following DA3's design of alternating within-view and cross-view layers:

**Within-view equivariant attention**: Tokens within the same view attend to each other. The geometric context (ray directions) provides the type-$1$+ features. Within a single view, tokens at different spatial locations have different ray directions, providing the geometric diversity needed for meaningful equivariant attention.

**Cross-view equivariant attention**: Tokens from different views attend to each other. This is where equivariance matters most: patches viewing the same 3D point from different cameras should have their geometric features related by the relative camera rotation.

For two patches $i$ (from view $a$) and $j$ (from view $b$) observing the same 3D point, if the relative camera rotation is $R_{ab}$, then the type-$\ell$ features should satisfy:

$$\mathbf{f}_j^\ell \approx D^{(\ell)}(R_{ab}) \mathbf{f}_i^\ell \quad (\text{up to the learned semantic content}).$$

This consistency is **automatically** maintained by the equivariant attention, whereas standard attention must learn it from data.

### 5.6 Position Encoding in the Equivariant Setting

Standard positional encodings (sinusoidal, RoPE, learned) are scalars and break equivariance if they depend on absolute spatial coordinates. Solutions:

**Invariant positional encoding.** Encode positions via invariant quantities only:
- Pairwise distances $\|\mathbf{x}_i - \mathbf{x}_j\|$ (for 3D position-aware attention).
- Within-view: use pixel coordinates $(u, v)$ as they are intrinsic to the image (invariant to 3D rotation).
- Cross-view: encode the angle between ray directions $\cos^{-1}(\hat{\mathbf{d}}_i \cdot \hat{\mathbf{d}}_j)$ (an invariant).

**Equivariant positional encoding.** Use spherical harmonics of the ray direction $Y_\ell(\hat{\mathbf{d}}_i)$ as positional features. These transform equivariantly and can be added to the type-$\ell$ features. This is the geometric analogue of sinusoidal positional encoding: spherical harmonics form a complete basis for functions on $S^2$, just as complex exponentials form a basis for functions on the line.

### 5.7 The Equivariant DPT Head

The DPT head in MapAnything/DA3 decodes patch tokens into dense per-pixel predictions. We need equivariant versions:

**Depth prediction (scalar output, $\ell = 0$).** Extract the type-$0$ features from the equivariant tokens, pass through a standard DPT head. Depth is a scalar quantity (invariant under rotation of the scene expressed in the camera frame), so this requires no special treatment.

**Ray direction prediction (vector output, $\ell = 1$).** Extract the type-$1$ features and decode via an equivariant linear map to a single type-$1$ output (a 3D vector per pixel). Then normalize to get $\hat{\mathbf{d}} \in S^2$. This is equivariant: rotating the scene rotates the predicted ray directions.

**Pose prediction.** The pose head extracts invariant features (type-$0$) for the rotation prediction on $\mathrm{SO}(3)$ -- see Phase 4 for the loss function and Phase 5 for the prediction parameterization.

---

## 6. Phase 4: Lie Group Loss Functions

**Goal**: Replace ad-hoc regression losses on rotation and pose parameters with geometrically principled loss functions derived from the Riemannian structure of $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$.

**Duration**: Weeks 10--16 (overlapping with Phase 2/3).

### 6.1 Geodesic Distance on SO(3)

$\mathrm{SO}(3)$ is a compact Riemannian manifold with the bi-invariant metric induced by the Killing form. The geodesic distance between $R_1, R_2 \in \mathrm{SO}(3)$ is:

$$d_{\mathrm{geo}}(R_1, R_2) = \|\log(R_1^\top R_2)\|_F = \frac{\theta}{\sqrt{2}}$$

where $\theta = \arccos\!\left(\frac{\mathrm{tr}(R_1^\top R_2) - 1}{2}\right) \in [0, \pi]$ is the rotation angle of the relative rotation $R_1^\top R_2$.

**Derivation.** The bi-invariant metric on $\mathrm{SO}(3)$ is $\langle X, Y \rangle = -\frac{1}{2}\mathrm{tr}(XY)$ for $X, Y \in \mathfrak{so}(3)$. Geodesics are one-parameter subgroups $R(t) = R_0 \exp(t\hat{\omega})$. The length of the geodesic from $I$ to $\exp(\hat{\omega})$ is:

$$L = \int_0^1 \sqrt{\langle \hat{\omega}, \hat{\omega} \rangle} \, dt = \sqrt{-\frac{1}{2}\mathrm{tr}(\hat{\omega}^2)} = \|\omega\|.$$

By bi-invariance, $d_{\mathrm{geo}}(R_1, R_2) = d_{\mathrm{geo}}(I, R_1^\top R_2) = \|\log(R_1^\top R_2)^\vee\|$ where $\vee$ is the vee map (inverse of hat).

**Numerical stability.** The $\arccos$ is numerically unstable near $\theta = 0$ and $\theta = \pi$. Use:

$$\theta = 2 \arcsin\!\left(\frac{\|\log(R_1^\top R_2)\|_F}{2}\right)$$

or the stable formula via the Frobenius norm of the rotation matrix difference:

$$d_{\mathrm{chordal}}(R_1, R_2) = \|R_1 - R_2\|_F = 2\sqrt{2}\sin(\theta/2).$$

The chordal distance is monotonically related to the geodesic distance and is often preferred for optimization stability. The relationship is:

$$d_{\mathrm{chordal}} = 2\sqrt{2} \sin\!\left(\frac{d_{\mathrm{geo}}}{\sqrt{2} \cdot 2}\right).$$

**Recommended loss:**

$$\mathcal{L}_{\mathrm{rot}} = \frac{1}{N}\sum_{i=1}^{N} \arccos\!\left(\frac{\mathrm{tr}(\hat{R}_i^\top R_i) - 1}{2}\right)$$

with the $\arccos$ clamped to $[-1+\epsilon, 1-\epsilon]$ for stability.

### 6.2 Distance on SE(3)

$\mathrm{SE}(3)$ does **not** have a canonical bi-invariant metric (unlike $\mathrm{SO}(3)$), because it is not semisimple. There are several options:

**Option 1: Left-invariant metric.** Choose an inner product on $\mathfrak{se}(3) = \mathfrak{so}(3) \oplus \mathbb{R}^3$:

$$\langle (\omega_1, v_1), (\omega_2, v_2) \rangle = \lambda_R \, \omega_1^\top \omega_2 + \lambda_t \, v_1^\top v_2$$

with hyperparameters $\lambda_R, \lambda_t > 0$ balancing rotation and translation. The geodesic distance is then:

$$d_{\mathrm{SE(3)}}(g_1, g_2) = \sqrt{\lambda_R \|\omega\|^2 + \lambda_t \|v\|^2}$$

where $\xi = (\omega, v) = \log(g_1^{-1} g_2) \in \mathfrak{se}(3)$.

The $\mathrm{SE}(3)$ logarithm is:
$$\log\!\begin{pmatrix} R & t \\ 0 & 1\end{pmatrix} = \begin{pmatrix} \hat{\omega} & V^{-1}t \\ 0 & 0\end{pmatrix}$$

where $\hat{\omega} = \log(R)$ and $V = I + \frac{1 - \cos\theta}{\theta^2}\hat{\omega} + \frac{\theta - \sin\theta}{\theta^3}\hat{\omega}^2$.

**Option 2: Decoupled loss.** Treat rotation and translation independently:

$$\mathcal{L}_{\mathrm{pose}} = \lambda_R \, d_{\mathrm{geo}}(\hat{R}, R) + \lambda_t \, \|\hat{t} - t\|_2.$$

This is simpler and often works well in practice. MapAnything already uses a similar decomposition.

**Recommended approach:** Start with the decoupled loss (Option 2) as the baseline, then experiment with the full $\mathrm{SE}(3)$ geodesic loss (Option 1) and measure whether the coupling provides benefit.

### 6.3 Quaternion Losses Done Right

If the network predicts quaternions $\hat{q} \in S^3 \subset \mathbb{R}^4$ (which MapAnything does), the losses should respect the $\mathrm{SU}(2) \to \mathrm{SO}(3)$ double cover:

**Chordal loss on $S^3 / \{\pm 1\}$:**
$$\mathcal{L}_{\mathrm{quat}} = \min(\|\hat{q} - q\|_2^2, \|\hat{q} + q\|_2^2) = 2(1 - |\hat{q} \cdot q|).$$

**Geodesic loss on $\mathrm{SO}(3)$ via quaternions:**
$$\mathcal{L}_{\mathrm{quat-geo}} = 2\arccos(|\hat{q} \cdot q|).$$

This is exactly the geodesic distance $\theta$ (the rotation angle), since $\cos(\theta/2) = |\hat{q} \cdot q|$.

**Gradient analysis.** The gradient of the geodesic loss with respect to $\hat{q}$:

$$\frac{\partial \mathcal{L}}{\partial \hat{q}} = -\frac{2 \cdot \mathrm{sign}(\hat{q} \cdot q)}{\sqrt{1 - (\hat{q} \cdot q)^2}} \cdot q.$$

This has a singularity at $\hat{q} \cdot q = \pm 1$ (when the rotation is exact). In practice, clamp the argument of $\arccos$ away from $\pm 1$ or use the chordal loss as a smooth surrogate.

### 6.4 Losses on the Predicted Ray Map

DA3 predicts ray maps $\mathbf{M} \in \mathbb{R}^{H \times W \times 6}$ where the last 3 channels are ray directions $\mathbf{d} \in \mathbb{R}^3$ (not necessarily unit-normalized). The direction component lives on $S^2$ after normalization.

**Angular loss for ray directions:**
$$\mathcal{L}_{\mathrm{ray}} = \frac{1}{HW}\sum_{h,w} \arccos(\hat{\mathbf{d}}_{h,w} \cdot \mathbf{d}^*_{h,w})$$

where $\hat{\mathbf{d}}, \mathbf{d}^*$ are unit-normalized predicted and ground-truth directions.

**Cosine similarity loss** (smoother gradient):
$$\mathcal{L}_{\mathrm{ray-cos}} = \frac{1}{HW}\sum_{h,w} (1 - \hat{\mathbf{d}}_{h,w} \cdot \mathbf{d}^*_{h,w}).$$

Note that MapAnything's ray loss $\mathcal{L}_{\mathrm{rays}} = \sum_i \|\hat{R}_i - R_i\|$ is essentially an L1 loss on the ray direction vectors, which is a chordal-type distance and is a valid alternative.

---

## 7. Phase 5: Gauge-Equivariant Ray Prediction

**Goal**: Model the ray map prediction as a section of a fiber bundle, using spherical harmonics as the natural basis for functions on $S^2$, ensuring that rotated inputs produce correspondingly rotated ray fields.

**Duration**: Weeks 20--30 (overlapping with Phase 3).

### 7.1 The Ray Map as a Section of a Bundle

**Setup.** Consider the image domain $\mathcal{I} = \{1, \ldots, H\} \times \{1, \ldots, W\}$ (or its continuous version $[0,1]^2$). At each pixel $p = (u,v)$, the predicted ray direction is a unit vector $\hat{\mathbf{d}}_p \in S^2$.

The collection $\{\hat{\mathbf{d}}_p\}_{p \in \mathcal{I}}$ is a **section** of the trivial bundle $\mathcal{I} \times S^2 \to \mathcal{I}$. However, when we consider the action of camera rotations, the bundle acquires nontrivial structure.

**Camera rotation action.** If the camera undergoes rotation $R \in \mathrm{SO}(3)$, the ray direction at pixel $p$ transforms as:
$$\hat{\mathbf{d}}_p \mapsto R \hat{\mathbf{d}}_p.$$

This is a **global** $\mathrm{SO}(3)$ action on the section (all pixels rotate the same way). An equivariant network should predict ray maps that transform covariantly:

$$f_\theta(R \text{ (rotated input)})_p = R \cdot f_\theta(\text{input})_p.$$

### 7.2 Spherical Harmonics Decomposition of the Ray Map

Expand the predicted ray direction field in spherical harmonics. For each pixel $p$, the predicted direction $\hat{\mathbf{d}}_p \in S^2$ has Cartesian components $(d_x, d_y, d_z)_p$. Each component is a scalar field over the image. But the key insight is that the **angular** structure of the ray map (how directions vary over the field of view) can be captured by spherical harmonics.

**Equivariant ray prediction.** Predict the ray map as:
$$\hat{\mathbf{d}}_p = \sum_{\ell=0}^{L} \sum_{m=-\ell}^{\ell} c_{\ell m}(p) \, \mathbf{Y}_\ell^m$$

where $c_{\ell m}(p)$ are scalar coefficient maps predicted by the network, and $\mathbf{Y}_\ell^m$ are **vector** spherical harmonics (type-$1$ CG-coupled with type-$\ell$ scalars to give type-$1$ output).

More precisely, expand using the $\ell = 1$ irrep (since the output is a 3D vector):

$$\hat{\mathbf{d}}_p = \sum_{c} w_c(p) \, \hat{\mathbf{e}}_c$$

where $\hat{\mathbf{e}}_c$ are the three standard basis vectors and $w_c(p)$ are the predicted components. Under rotation $R$, we need $w_c(p) \to \sum_{c'} R_{c'c} w_c(p)$.

**In the equivariant architecture**, the type-$1$ features at pixel $p$ already transform this way. So the ray prediction is simply:

$$\hat{\mathbf{d}}_p = \mathrm{EquivLinear}_{1 \to 1}(\mathbf{f}_p^{(\ell=1)}), \quad \text{then normalize.}$$

This is the simplest and most natural approach: the type-$1$ output of the equivariant transformer is directly the ray direction.

### 7.3 Frame Bundle Interpretation

**The frame bundle $\mathrm{F}\mathcal{I}$** over the image $\mathcal{I}$ at each pixel assigns a local frame (coordinate basis of the tangent plane). For a pinhole camera with intrinsics $K$, the mapping $p \mapsto K^{-1}p$ defines a canonical section of this frame bundle.

**Gauge transformations.** Changing the camera intrinsics $K \to K'$ changes the local frame at each pixel, which is a **gauge transformation**. The ray map is gauge-invariant in the sense that the 3D ray direction $\mathbf{d} = RK^{-1}p$ does not depend on the choice of pixel coordinates (given fixed calibration).

**Equivariant network on the frame bundle.** The network prediction can be decomposed:
1. **Gauge-independent features**: Computed by the equivariant transformer, carrying type-$\ell$ irreps.
2. **Gauge-dependent projection**: The DPT head maps features back to pixel space, which depends on $K$. This is where the camera intrinsics enter.

For the equivariant architecture, the key insight is: **separate the extrinsic equivariance (SO(3) rotation) from the intrinsic gauge structure (camera calibration)**. The equivariant transformer handles the former; the DPT head with camera conditioning handles the latter.

### 7.4 Spherical CNNs for Dense Ray Prediction

If the field of view is large (e.g., panoramic images), it may be beneficial to process features on $S^2$ directly rather than on the image plane. In this case:

**Spherical convolution.** For functions $f, g$ on $S^2$, the convolution is:
$$(f * g)(\hat{n}) = \int_{\mathrm{SO}(3)} f(R\hat{n}_0) \, g(R^{-1}\hat{n}) \, dR$$

where $\hat{n}_0$ is a reference direction. In the spherical harmonics basis:
$$\widehat{(f*g)}_\ell^m = \sqrt{\frac{4\pi}{2\ell+1}} \hat{f}_\ell^0 \, \hat{g}_\ell^m.$$

This is the spherical analogue of the convolution theorem. Spherical CNNs (Cohen et al., 2018) implement this efficiently.

**For narrow field-of-view cameras** (the common case in MapAnything/DA3), the image plane is a good local chart of $S^2$ and standard planar processing suffices. The equivariant transformer handles the rotation equivariance without needing a full spherical CNN.

---

## 8. Phase 6: Training Strategy

**Goal**: Develop a training pipeline that exploits the equivariant architecture while managing the computational overhead.

**Duration**: Weeks 24--36 (overlapping with evaluation).

### 8.1 Curriculum Learning

**Stage 1: Pre-train equivariant layers on synthetic data (Weeks 24--28).**
- Use datasets with exact ground-truth geometry and camera poses (e.g., ScanNet++, Hypersim, TartanAir).
- Start with a small number of views (2--4) and short sequences.
- Train only the equivariant transformer and prediction heads; keep DINOv2 frozen.
- Use low maximum degree $L_{\max} = 1$ (scalar + vector features only).

**Stage 2: Increase geometric complexity (Weeks 28--32).**
- Increase to $L_{\max} = 2$ (add quadrupole features).
- Increase number of views to 8--18 (matching MapAnything's training regime).
- Begin mixed training on real + synthetic data.
- Introduce the full loss function including ray, depth, pose, and pointmap losses.

**Stage 3: Fine-tune on real-world data (Weeks 32--36).**
- Following DA3's teacher-student paradigm: use pseudo-labels from a teacher model to supervise on real-world data.
- Enable camera conditioning (inject known camera parameters when available, following MapAnything's flexible input scheme).

### 8.2 Data Augmentation under SE(3)

A key advantage of equivariant architectures is that **SE(3) data augmentation becomes a consistency check rather than a learning requirement**.

**Standard augmentation (for baselines):** Apply random rotation $R$ to all camera poses $(R_i, t_i) \mapsto (RR_i, Rt_i)$ and to all 3D points $\mathbf{P} \mapsto R\mathbf{P} + t$. The model must learn to produce the same reconstruction (up to the applied transform) -- this is not guaranteed and must be learned from data.

**With equivariant architecture:** The equivariance is guaranteed by construction. Augmentation can be used for:
1. **Verifying equivariance** (a debugging tool): Check that predictions before and after augmentation are exactly related by the transform.
2. **Breaking approximate symmetries**: Augment with transformations that the architecture is NOT equivariant to (e.g., scale changes, non-rigid deformations) to improve generalization.
3. **Training the lifting module**: The geometric lifting module (Section 5.2) maps DINOv2 features to steerable features using ray directions. Augmenting the ray directions ensures robust lifting.

### 8.3 Efficiency Considerations

**The cost of equivariance.** The CG tensor product is the dominant cost. For features with maximum degree $L$ and $C$ channels per type:

| Operation | Standard Transformer | Equivariant Transformer |
|-----------|---------------------|-------------------------|
| Linear layer | $O(C^2)$ | $O(C^2 \cdot L)$ per type (but Schur block-diagonal) |
| Attention (QK) | $O(N^2 C)$ | $O(N^2 C L)$ (sum over types) |
| CG tensor product | N/A | $O(C^2 L^3)$ per pair |
| Memory per token | $O(C)$ | $O(C \cdot L^2)$ (features grow as $(L+1)^2$) |

**Mitigation strategies:**

1. **Keep $L_{\max}$ small.** $L_{\max} = 2$ gives types $\{0, 1, 2\}$ with dimensions $\{1, 3, 5\}$, for a total of 9 components per channel. This is manageable.

2. **Sparse CG paths.** Do not compute all possible CG couplings. Select only the most informative paths (e.g., $1 \otimes 1 \to 0, 1, 2$ but skip $2 \otimes 2 \to 4$).

3. **Hybrid architecture.** Use equivariant attention only in the cross-view layers (where geometric consistency matters most). Within-view layers can use standard attention on scalar features + positional encoding.

4. **Mixed-precision.** The CG tensor products can be computed in FP16/BF16. The Wigner D-matrices are orthogonal, so numerical errors from low precision are bounded.

5. **Flash-attention adaptation.** The invariant attention weights (Section 4.3) are standard softmax attention on scalar features. The value aggregation is a weighted sum. Both are compatible with Flash Attention kernels if we treat the type-$\ell$ features as additional "head" dimensions.

**Estimated overhead.** For $L_{\max} = 2$ with hybrid architecture (equivariant cross-view only), expect approximately a 2--3x increase in FLOPs for the transformer layers compared to the baseline. Given that the DINOv2 backbone (frozen) accounts for a significant fraction of total compute, the end-to-end overhead should be 30--50%.

### 8.4 Optimizer and Hyperparameters

- **Optimizer**: AdamW with weight decay $10^{-2}$.
- **Learning rate**: Peak $2 \times 10^{-4}$ with cosine decay and 8k-step warmup (following MapAnything).
- **Batch size**: Dynamically adjusted to keep token count constant (following DA3). With the overhead of equivariant features, may need to reduce from DA3's 128 H100 training to a more modest scale.
- **Loss weights**: Initialize with MapAnything's loss weights (Eq. 2 in the paper), replacing the rotation loss with the geodesic loss. Tune $\lambda_R$ and $\lambda_t$ in the SE(3) loss via grid search.

### 8.5 Equivariance Verification During Training

Add a **equivariance consistency loss** as a regularizer during training:

$$\mathcal{L}_{\mathrm{equiv}} = \mathbb{E}_{R \sim \mathrm{Uniform}(\mathrm{SO}(3))} \left[\sum_\ell \|f_\theta^\ell(R \cdot \text{input}) - D^{(\ell)}(R) f_\theta^\ell(\text{input})\|^2\right].$$

In an exactly equivariant architecture, this is zero by construction. In the hybrid architecture (where the DINOv2 backbone breaks exact equivariance), this loss encourages the equivariant layers to compensate for the backbone's non-equivariance.

Compute this periodically (e.g., every 1000 steps) on a validation batch rather than every step, to avoid the cost of double forward passes.

---

## 9. Phase 7: Evaluation and Benchmarks

**Goal**: Rigorously evaluate the equivariant model against baselines on standard 3D reconstruction benchmarks, with special attention to metrics that quantify equivariance benefits.

**Duration**: Weeks 32--40.

### 9.1 Standard Benchmarks

Follow DA3's Visual Geometry Benchmark (5 datasets, 89+ scenes):

| Dataset | Tasks | Metrics |
|---------|-------|---------|
| ScanNet++ | Depth, Pose, Reconstruction | AbsRel, $\delta_1$, ATE, RTE, RPE, Accuracy, Completion |
| ETH3D | Depth, Pose | AbsRel, ATE, RPE |
| DTU | Reconstruction | Accuracy, Completion, Overall |
| 7Scenes | Pose | ATE, RPE |
| HiRoom | Depth, Pose | AbsRel, ATE |

Additionally, follow MapAnything's evaluation on 12+ task configurations (uncalibrated SfM, calibrated MVS, monocular depth, depth completion, camera localization).

### 9.2 Equivariance-Specific Metrics

**Rotation consistency error (RCE).** For a set of test rotations $\{R_k\}_{k=1}^{K}$ sampled uniformly on $\mathrm{SO}(3)$:

$$\mathrm{RCE} = \frac{1}{K} \sum_{k=1}^{K} \frac{1}{N_{\mathrm{points}}} \sum_{p} \|\hat{\mathbf{P}}_k(p) - R_k \hat{\mathbf{P}}_0(p)\|$$

where $\hat{\mathbf{P}}_0$ is the baseline prediction and $\hat{\mathbf{P}}_k$ is the prediction on the scene rotated by $R_k$. For a perfectly equivariant model, RCE = 0.

**Pose equivariance error.** If the scene is rotated by $R$, the predicted camera poses should rotate accordingly: $\hat{R}_i^{\mathrm{new}} = R\hat{R}_i^{\mathrm{old}}$. Measure:

$$\mathrm{PEE} = \frac{1}{N} \sum_{i} d_{\mathrm{geo}}(\hat{R}_i^{\mathrm{new}}, R\hat{R}_i^{\mathrm{old}}).$$

**Sample efficiency.** Train both the equivariant and baseline models on subsets of the training data (10%, 25%, 50%, 100%) and plot performance vs. data size. The equivariant model should show stronger performance in the low-data regime due to the built-in geometric inductive bias.

### 9.3 Ablation Studies

1. **$L_{\max}$ ablation**: Compare $L_{\max} \in \{0, 1, 2, 3\}$. At $L_{\max} = 0$ (scalars only), the equivariant transformer reduces to a standard transformer, providing the baseline.
2. **Equivariant layers ablation**: Vary the number of equivariant cross-view layers (0, 4, 8, 12, 24) while keeping total depth constant by filling in standard layers.
3. **Loss function ablation**: Compare geodesic vs. chordal vs. quaternion L2 losses.
4. **Lifting module ablation**: Compare spherical harmonic lifting vs. CG lifting vs. learned lifting.
5. **Computational cost**: Report FLOPs, throughput (images/sec), and memory for each configuration.

### 9.4 Visualization

- **Equivariance heatmaps**: For each pixel, visualize the RCE (how much the prediction changes under rotation). High values indicate regions where equivariance is broken.
- **Attention pattern analysis**: Visualize the invariant attention weights $\alpha_{ij}$ and compare with baseline attention. Equivariant attention should exhibit more geometrically structured patterns.
- **Type-$\ell$ feature maps**: Visualize the norm $\|\mathbf{f}^\ell_p\|$ of each type's features across the image. Type-$1$ features should be high at edges and boundaries; type-$2$ features at corners and high-curvature regions.

---

## 10. Timeline with Milestones

| Week | Phase | Milestone | Deliverable |
|------|-------|-----------|-------------|
| 1--3 | 1 | Implement spherical harmonics, Wigner-D | Verified `SphericalHarmonics`, `WignerD` modules |
| 4--6 | 1 | Implement CG tensor products, equivariant layers | Verified `CGTensorProduct`, `EquivLinear`, `GatedNonlinearity` |
| 7--10 | 2 | Design equivariant attention mechanism | Working `EquivAttention` module with equivariance tests |
| 11--14 | 2 | Multi-head equivariant attention, layer norm | Complete equivariant transformer block |
| 10--16 | 4 | Implement Lie group losses | `GeodesicLoss`, `SE3Loss` modules; comparison with baselines |
| 15--20 | 3 | Hybrid architecture: DINOv2 + equivariant transformer | End-to-end trainable model on toy dataset |
| 20--24 | 3+5 | Equivariant DPT head, ray prediction | Full architecture with all prediction heads |
| 24--28 | 6 | Stage 1 training (synthetic data, $L_{\max}=1$) | Trained model, initial quantitative results |
| 28--32 | 6 | Stage 2 training ($L_{\max}=2$, real+synthetic) | Improved model, ablation studies begun |
| 32--36 | 6+7 | Stage 3 training (teacher-student) + evaluation | Full evaluation on DA3/MapAnything benchmarks |
| 36--40 | 7 | Comprehensive evaluation + paper writing | Complete paper draft with all experiments |
| 40--44 | -- | Paper revision, additional experiments | Camera-ready submission |

**Total estimated duration: 10--11 months.**

**Key checkpoints:**
- **Month 3**: Working equivariant attention module with verified equivariance properties.
- **Month 5**: End-to-end trainable architecture producing reasonable (if not SOTA) 3D reconstructions.
- **Month 8**: Competitive or superior results on at least one benchmark compared to the non-equivariant baseline.
- **Month 10**: Comprehensive evaluation and paper draft.

---

## 11. Key Risks and Mitigations

### Risk 1: Computational Overhead Makes Training Infeasible

**Risk level**: High.

**Details**: CG tensor products are expensive. With $L_{\max} = 2$ and large feature dimensions, the equivariant transformer could be 5--10x slower than standard attention.

**Mitigations**:
- Start with $L_{\max} = 1$ (only scalar + vector), which has minimal overhead.
- Use the hybrid architecture (equivariant cross-view only, standard within-view).
- Exploit the `e3nn` library's optimized CUDA kernels for CG products.
- Consider `eSCN` (Passaro & Zitnick, 2023) efficient equivariant convolutions as an alternative to full CG products.
- If necessary, reduce the model size (fewer layers, fewer channels) and rely on the equivariant inductive bias to compensate.

### Risk 2: DINOv2 Backbone Breaks Exact Equivariance

**Risk level**: Medium.

**Details**: The DINOv2 backbone uses standard attention with absolute positional encodings, which is not $\mathrm{SO}(3)$-equivariant. The equivariant layers operate on top of non-equivariant features.

**Mitigations**:
- The lifting module (Section 5.2) can partially compensate by projecting DINOv2 features onto the equivariant structure using geometric context (ray directions).
- The equivariance consistency loss (Section 8.5) can regularize the model toward approximate equivariance.
- **Longer-term**: Train an equivariant backbone from scratch (e.g., a spherical CNN or equivariant ViT), but this is a separate research project.
- **Ablation**: Measure the actual equivariance error introduced by DINOv2 and quantify how much the equivariant layers can compensate.

### Risk 3: Equivariance Does Not Improve Performance

**Risk level**: Medium.

**Details**: It is possible that current models with data augmentation already approximate equivariance well enough, and the architectural inductive bias provides no additional benefit.

**Mitigations**:
- Focus evaluation on the **low-data regime** where inductive biases matter most.
- Evaluate on **distribution shift** scenarios (e.g., training on indoor, testing on outdoor) where equivariance guarantees should provide robustness.
- Even if accuracy improvements are marginal, the equivariant architecture provides **formal guarantees** (consistency under rotation) that are valuable for safety-critical applications (robotics, autonomous driving).
- The equivariance-specific metrics (RCE, PEE) may show significant improvements even if standard metrics improve only modestly.

### Risk 4: Numerical Instability of Lie Group Operations

**Risk level**: Low-Medium.

**Details**: The matrix logarithm $\log: \mathrm{SO}(3) \to \mathfrak{so}(3)$ has singularities at $\theta = 0$ (trivial rotation) and $\theta = \pi$ (half-turn). The $\arccos$ function has unbounded derivatives near $\pm 1$.

**Mitigations**:
- Use numerically stable implementations: Taylor expansions near singularities, clamping of $\arccos$ arguments.
- Use the chordal distance $\|R_1 - R_2\|_F$ as a smooth surrogate when the geodesic distance is unstable.
- Test with rotations near the singularities and verify gradient stability.
- PyTorch's `torch.matrix_exp` and custom `matrix_log` with special-case handling.

### Risk 5: Scope Creep / Excessive Mathematical Ambition

**Risk level**: Medium.

**Details**: The full program (equivariant attention + gauge-equivariant ray prediction + Lie group losses + fiber bundle theory) is very ambitious. Trying to implement everything simultaneously may lead to no concrete results.

**Mitigations**:
- **Prioritize ruthlessly.** The minimum viable contribution is: equivariant attention + geodesic loss + standard (non-equivariant) DPT head. This is achievable in 6--7 months.
- The gauge-equivariant ray prediction (Phase 5) is a natural extension but can be deferred to a follow-up paper.
- Each phase produces independently valuable and publishable results.

---

## 12. Essential Reading List

### Core: Equivariant Neural Networks

1. **Bronstein et al.** (2021). "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." *arXiv:2104.13478*. [The definitive reference. Read Chapters 3 (symmetry), 5 (equivariant maps), and 8 (gauges).]

2. **Thomas et al.** (2018). "Tensor Field Networks: Rotation- and Translation-Equivariant Neural Networks for 3D Point Clouds." *arXiv:1802.08219*. [The original SE(3)-equivariant architecture for point clouds. Introduces CG tensor product layers.]

3. **Fuchs et al.** (2020). "SE(3)-Transformers: 3D Roto-Translation Equivariant Attention Networks." *NeurIPS 2020*. [Equivariant attention mechanism for point clouds. Direct precursor to our work.]

4. **Geiger & Smidt** (2022). "e3nn: Euclidean Neural Networks." *arXiv:2207.09453*. [The software library. Read the documentation and tutorials for implementation guidance.]

5. **Passaro & Zitnick** (2023). "Reducing SO(3) Convolutions to SO(2) for Efficient Equivariant GNNs." *ICML 2023*. [eSCN: efficient equivariant convolutions. Critical for scalability.]

6. **Liao & Smidt** (2023). "Equiformer: Equivariant Graph Attention Transformer for 3D Atomistic Graphs." *ICLR 2023*. [Equivariant transformer for molecular property prediction. Closest existing work to what we propose.]

### Core: Lie Groups and Geometry

7. **Hall, Brian C.** (2015). *Lie Groups, Lie Algebras, and Representations: An Elementary Introduction.* Springer. [Chapters 1--5 for the Lie theory needed.]

8. **Chirikjian, Gregory S.** (2012). *Stochastic Models, Information Theory, and Lie Groups, Volume 2.* Birkhauser. [Chapters on SO(3), SE(3), and harmonic analysis on Lie groups. Directly relevant to diffusion on SO(3) (Direction 3 crossover).]

9. **Stillwell, John** (2008). *Naive Lie Theory.* Springer. [A gentle introduction if Hall is too dense.]

### Core: 3D Reconstruction (The Baseline Papers)

10. **MapAnything** (Keetha et al., 2025). "MapAnything: Universal Feed-Forward Metric 3D Reconstruction." [The factored scene representation, alternating-attention transformer, and multi-task loss that we aim to improve.]

11. **Depth Anything 3** (Lin et al., 2025). "Depth Anything 3: Recovering the Visual Space from Any Views." [The depth-ray representation, DLT-based camera recovery, and minimal architecture philosophy.]

12. **D4RT** (Zhang et al., 2025). "Efficiently Reconstructing Dynamic Scenes One D4RT at a Time." [Query-based 4D reconstruction. Relevant for extending equivariant transformers to dynamic scenes.]

13. **DUSt3R** (Wang et al., 2024). "DUSt3R: Geometric 3D Vision Made Easy." [The progenitor of the feed-forward reconstruction paradigm.]

14. **VGGT** (Wang et al., 2025). "VGGT: Visual Geometry Grounded Transformer." [Multi-view transformer with global attention for dense 3D prediction.]

### Supplementary: Representation Theory and Spherical Harmonics

15. **Wigner, Eugene P.** (1959). *Group Theory and Its Application to the Quantum Mechanics of Atomic Spectra.* Academic Press. [The original source for Wigner D-matrices and CG coefficients.]

16. **Varshalovich et al.** (1988). *Quantum Theory of Angular Momentum.* World Scientific. [Comprehensive reference for CG coefficients, 3j/6j symbols, and spherical harmonics.]

17. **Cohen et al.** (2018). "Spherical CNNs." *ICLR 2018*. [Convolutions on $S^2$ and $\mathrm{SO}(3)$ via generalized FFT.]

18. **Esteves et al.** (2018). "Learning SO(3) Equivariant Representations with Spherical CNNs." *ECCV 2018*. [Spherical CNNs for 3D shape analysis.]

### Supplementary: Fiber Bundles and Gauge Theory

19. **Cohen et al.** (2019). "Gauge Equivariant Convolutional Networks and the Icosahedral CNN." *ICML 2019*. [Gauge equivariance on manifolds with discrete structure groups.]

20. **de Haan, Weiler, Cohen & Welling** (2021). "Gauge Equivariant Mesh CNNs: Anisotropic Convolutions on Geometric Graphs." *ICLR 2021*. [Gauge-equivariant processing on meshes.]

21. **Nakahara, Mikio** (2003). *Geometry, Topology and Physics.* CRC Press. [Chapters 9--11 for fiber bundles and connections. A physics-oriented but rigorous treatment.]

### Supplementary: Riemannian Diffusion (Direction 3 Crossover)

22. **De Bortoli et al.** (2022). "Riemannian Score-Based Generative Modelling." *NeurIPS 2022*. [Score-based diffusion on Riemannian manifolds.]

23. **Leach et al.** (2022). "Denoising Diffusion Probabilistic Models on SO(3) for Rotational Alignment." *ICLR 2022 Workshop*. [Diffusion on SO(3) for molecular applications; directly relevant to rotation prediction.]

24. **Yim et al.** (2023). "SE(3) Diffusion Model with Application to Protein Backbone Generation." *ICML 2023*. [Full SE(3) diffusion; relevant for pose generation.]

---

*This roadmap was prepared March 2026 based on analysis of the research proposal and source papers (MapAnything, Depth Anything 3, D4RT). It is designed for a PhD student with strong mathematical background aiming to build SE(3)-equivariant transformers for feed-forward 3D reconstruction.*
