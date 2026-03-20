# Chapter 3: Representation Theory — How Rotations Act on Different Kinds of Data

## The Question

We know what SO(3) is — the group of 3D rotations. We know what a rotation does to a 3D point: multiply by a rotation matrix $R$.

But what does a rotation do to a **scalar** like temperature? (Nothing — temperature doesn't care about orientation.)

What does it do to a **matrix** like the stress tensor of a material? (Something more complicated than just multiplying by $R$.)

Different kinds of data transform differently under rotations. **Representation theory** is the mathematical framework for classifying ALL the different ways a group can act on vector spaces.

---

## 3.1 What Is a Representation?

A **representation** of a group $G$ on a vector space $V$ is a map:

$$\rho: G \to GL(V)$$

that preserves the group structure: $\rho(g_1 \cdot g_2) = \rho(g_1) \cdot \rho(g_2)$.

In plain English: a representation tells you **how to transform vectors in $V$ when the group acts**. The requirement $\rho(g_1 g_2) = \rho(g_1)\rho(g_2)$ means "doing two group operations and then transforming is the same as transforming twice."

### Concrete Examples for SO(3)

**Example 1: Scalars (the trivial representation)**

A temperature reading $T = 25°C$ doesn't change when you rotate the room.

$$\rho_0(R) = 1 \quad \text{for ALL rotations } R$$

This acts on $V = \mathbb{R}^1$. It's called the **trivial representation** because it does nothing.

**Example 2: Vectors (the standard representation)**

A velocity vector $\mathbf{v} = (v_x, v_y, v_z)$ rotates with the rotation:

$$\rho_1(R) = R \quad \text{(the rotation matrix itself)}$$

This acts on $V = \mathbb{R}^3$. When you rotate coordinates, vectors rotate with them.

**Example 3: Something more exotic**

Consider 3×3 symmetric traceless matrices (matrices $M$ with $M = M^T$ and $\text{tr}(M) = 0$). These form a 5-dimensional vector space. Under rotation $R$, they transform as:

$$M \mapsto R M R^T$$

This is NEITHER the trivial representation NOR the standard one — it's something new. It turns out this is a 5-dimensional representation.

---

## 3.2 Irreducible Representations (Irreps): The Atoms of Representation Theory

Some representations can be "broken down" into simpler pieces. An **irreducible representation (irrep)** is one that CANNOT be broken down further — it's an "atom."

**Formal definition**: A representation $\rho$ on $V$ is **irreducible** if $V$ has no proper subspace $W \subset V$ (other than $\{0\}$ and $V$ itself) that is preserved by all $\rho(g)$.

### The Complete List for SO(3)

Here's a stunning result from mathematics:

> **Theorem**: The irreducible representations of SO(3) are indexed by non-negative integers $\ell = 0, 1, 2, 3, \ldots$ and the $\ell$-th irrep has dimension $2\ell + 1$.

We write $D^{(\ell)}$ for the $\ell$-th irrep. Here's the catalog:

| $\ell$ | Name | Dimension | What transforms this way | Physics analogy |
|---------|------|-----------|--------------------------|----------------|
| 0 | Scalar | 1 | Temperature, mass, energy | Monopole |
| 1 | Vector | 3 | Velocity, force, position | Dipole |
| 2 | Quadrupole | 5 | Stress tensor (traceless symmetric) | Quadrupole |
| 3 | Octupole | 7 | Higher-order tensors | Octupole |
| $\ell$ | Type-$\ell$ | $2\ell+1$ | Degree-$\ell$ spherical harmonics | $2^\ell$-pole |

**This is the complete classification.** Every possible way SO(3) can act on a vector space is built by stacking (direct-summing) these irreps. There are no others.

### Why "Irreducible" Matters

Think of it like chemistry. Just as every molecule is made of atoms, every representation is made of irreps. Once you understand the atoms, you understand everything.

For neural networks: every kind of geometric data your network processes is a combination of type-0 (scalar), type-1 (vector), type-2 (quadrupole), etc. features. Understanding this decomposition is the key to building equivariant networks.

---

## 3.3 How Irreps Work: The Wigner D-Matrices

For each $\ell$ and each rotation $R$, we need the actual matrix $D^{(\ell)}(R)$ — a $(2\ell+1) \times (2\ell+1)$ matrix that tells us how type-$\ell$ data transforms.

These are the **Wigner D-matrices**, named after physicist Eugene Wigner.

### $\ell = 0$: The Trivial Case

$D^{(0)}(R) = (1)$ — a 1×1 "matrix" that's always 1. Scalars don't change under rotation.

### $\ell = 1$: Just the Rotation Matrix

$D^{(1)}(R) = R$ — the good old 3×3 rotation matrix. Vectors rotate the normal way.

### $\ell = 2$: A 5×5 Matrix

$D^{(2)}(R)$ is a 5×5 orthogonal matrix. Its entries are quadratic functions of the entries of $R$. For example, if $R$ is a rotation by angle $\theta$ around the z-axis, some entries involve $\cos(2\theta)$ and $\sin(2\theta)$.

### General Formula

For a rotation parameterized by Euler angles $(\alpha, \beta, \gamma)$:

$$D^{(\ell)}_{m'm}(\alpha, \beta, \gamma) = e^{-im'\alpha} \, d^{(\ell)}_{m'm}(\beta) \, e^{-im\gamma}$$

where $m, m' \in \{-\ell, -\ell+1, \ldots, \ell\}$ and $d^{(\ell)}_{m'm}(\beta)$ are the "Wigner small-d matrices" (involving Jacobi polynomials).

**Don't panic about the formula!** In practice:
1. You use a library like `e3nn` that computes these for you
2. What matters is the **properties**, not the formula

### Key Properties of Wigner D-Matrices

1. **Homomorphism**: $D^{(\ell)}(R_1 R_2) = D^{(\ell)}(R_1) D^{(\ell)}(R_2)$ — composing rotations works correctly
2. **Orthogonality**: $D^{(\ell)}(R)^T = D^{(\ell)}(R)^{-1}$ — these are orthogonal matrices (rotations preserve norms)
3. **Block diagonal structure**: If you stack irreps, the big matrix is block diagonal:

$$D(R) = \begin{pmatrix} D^{(0)}(R) & & & \\ & D^{(1)}(R) & & \\ & & D^{(2)}(R) & \\ & & & \ddots \end{pmatrix}$$

Different types don't mix under rotation — a type-1 vector stays type-1, a type-2 tensor stays type-2.

---

## 3.4 Steerable Features: How Neural Network Features Transform

In an equivariant neural network, the features at each layer are not just plain vectors of numbers. They are **steerable features** — vectors that transform in a known way under rotation.

### Definition

A **steerable feature** of type $\ell$ is a vector $\mathbf{f}^\ell \in \mathbb{R}^{2\ell+1}$ that transforms as:

$$\mathbf{f}^\ell \mapsto D^{(\ell)}(R) \, \mathbf{f}^\ell \quad \text{when the scene rotates by } R$$

### Multi-Type Features

In practice, network features carry MULTIPLE types simultaneously. A general feature is:

$$\mathbf{f} = \mathbf{f}^0 \oplus \mathbf{f}^1 \oplus \mathbf{f}^2 \oplus \cdots$$

where $\oplus$ means "stack them into one long vector." Under rotation $R$:

$$\mathbf{f} \mapsto D^{(0)}(R)\mathbf{f}^0 \oplus D^{(1)}(R)\mathbf{f}^1 \oplus D^{(2)}(R)\mathbf{f}^2 \oplus \cdots$$

Each block transforms independently according to its type.

### Example: A Feature with Scalars, Vectors, and Quadrupoles

Suppose we have:
- $n_0 = 128$ scalar channels (type-0)
- $n_1 = 32$ vector channels (type-1)
- $n_2 = 16$ quadrupole channels (type-2)

The total feature dimension is:
$$128 \times 1 + 32 \times 3 + 16 \times 5 = 128 + 96 + 80 = 304$$

Under rotation $R$:
- The 128 scalars don't change
- Each of the 32 vector channels gets multiplied by the 3×3 matrix $R$
- Each of the 16 quadrupole channels gets multiplied by the 5×5 matrix $D^{(2)}(R)$

**The "multiplicity" vs. "irrep" dimensions**: Notice that there are TWO kinds of dimensions here:
- **Multiplicity** ($n_\ell$): How many channels of each type. This is LEARNED — the network decides what to put in each channel.
- **Irrep dimension** ($2\ell+1$): How many components each type has. This is FIXED by the mathematics — you can't change it.

This distinction is crucial and will come up again when we discuss equivariant linear layers.

---

## 3.5 Schur's Lemma: The Key Constraint

**Schur's Lemma** is a foundational result that constrains what equivariant linear maps can look like.

> **Schur's Lemma**: If $D^{(\ell_1)}$ and $D^{(\ell_2)}$ are irreducible representations, then any linear map $W$ satisfying $W D^{(\ell_1)}(R) = D^{(\ell_2)}(R) W$ for all $R$ must be:
> - A scalar multiple of the identity, if $\ell_1 = \ell_2$
> - The zero map, if $\ell_1 \neq \ell_2$

### What This Means for Neural Networks

An equivariant linear layer $W$ (one that commutes with rotations) connecting features of different types is extremely constrained:

**You CANNOT linearly mix different types!** A type-1 vector can only be linearly mapped to another type-1 vector. A type-2 tensor can only be mapped to another type-2 tensor.

The equivariant linear layer is **block-diagonal**:

$$W = \begin{pmatrix} W_0 & & \\ & W_1 & \\ & & W_2 \end{pmatrix}$$

where $W_\ell \in \mathbb{R}^{n'_\ell \times n_\ell}$ acts on the multiplicity dimension of type-$\ell$ features.

**Practical consequence**: An equivariant linear layer from "$n_\ell$ copies of type $\ell$" to "$n'_\ell$ copies of type $\ell$" is just a $n'_\ell \times n_\ell$ matrix, applied identically to all $2\ell+1$ components. This is actually FEWER parameters than a standard linear layer — equivariance is also a form of weight sharing!

---

## 3.6 Why This Matters: The Power of Representations

Here's the summary of why representation theory is so important:

1. **Classification**: We know ALL the ways data can transform under rotations (indexed by $\ell$)
2. **Constraint**: Equivariant operations are tightly constrained (Schur's lemma) — this reduces the space of possible architectures and the number of learnable parameters
3. **Correctness**: Features tagged with their type automatically transform correctly — no learning needed
4. **Composability**: We can combine types using tensor products (next chapter) to get expressive nonlinear operations while maintaining equivariance

### An Analogy: Types in Programming

Think of irrep types like data types in programming:

| Representation Theory | Programming |
|----------------------|-------------|
| Type-$\ell$ irrep | Data type (int, float, vec3) |
| Schur's lemma | Type safety (can't add int to string) |
| Steerable feature | Typed variable |
| Equivariant linear layer | Type-safe function |
| CG tensor product | Operator overloading (multiply int × float → float) |

Just as type systems prevent bugs in programs, representation theory prevents "geometric bugs" in neural networks — operations that would break the rotation symmetry.

---

## 3.7 Summary

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| Representation | How a group acts on a vector space | Classifies all transformation behaviors |
| Irrep $D^{(\ell)}$ | An "atomic" representation of dimension $2\ell+1$ | Building blocks for all geometric features |
| Wigner D-matrix | The actual matrix for type-$\ell$ rotation | How to transform type-$\ell$ data |
| Steerable feature | A feature vector with a known transformation law | What equivariant networks process |
| Multiplicity $n_\ell$ | Number of copies of type $\ell$ | Learnable; determines network width |
| Schur's lemma | Equivariant maps are block-diagonal in type | Constrains architecture; reduces parameters |

**Next**: What are these type-$\ell$ features, concretely? They're spherical harmonics!
