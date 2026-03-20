# Chapter 4: Spherical Harmonics — The "Fourier Transform" on a Sphere

## The Big Idea in One Sentence

Just as sine and cosine waves form a basis for any periodic signal on a line, **spherical harmonics** form a basis for any function on a sphere.

---

## 4.1 Starting with Something Familiar: Fourier Series

You probably know that any periodic function $f(x)$ (with period $2\pi$) can be written as:

$$f(x) = a_0 + \sum_{n=1}^{\infty} \left[a_n \cos(nx) + b_n \sin(nx)\right]$$

The functions $\{\cos(nx), \sin(nx)\}$ are the **basis functions**. They have a special property: if you rotate the circle (shift $x$ by some amount $\phi$), each basis function transforms in a simple, predictable way:

$$\cos(n(x + \phi)) = \cos(n\phi)\cos(nx) - \sin(n\phi)\sin(nx)$$

The shifted function is a LINEAR COMBINATION of $\cos(nx)$ and $\sin(nx)$ of the same frequency $n$. Different frequencies don't mix!

**Spherical harmonics are exactly this, but for the sphere instead of the circle.**

---

## 4.2 Functions on the Sphere

A point on the sphere $S^2$ can be described by two angles:
- $\theta \in [0, \pi]$ — the polar angle (latitude, measured from the north pole)
- $\phi \in [0, 2\pi)$ — the azimuthal angle (longitude)

Or equivalently, by a unit vector $\hat{n} = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)$.

A function on the sphere, like a temperature map of the Earth, assigns a number to each direction: $f: S^2 \to \mathbb{R}$.

**Question**: Can we decompose $f$ into "frequency components" the way Fourier series decompose functions on a circle?

**Answer**: Yes! The basis functions are the **spherical harmonics** $Y_\ell^m(\theta, \phi)$.

---

## 4.3 What Spherical Harmonics Look Like

### The Indices

Each spherical harmonic is labeled by TWO indices:
- **Degree** $\ell = 0, 1, 2, 3, \ldots$ — analogous to frequency
- **Order** $m = -\ell, -\ell+1, \ldots, \ell-1, \ell$ — distinguishes the $2\ell+1$ harmonics of the same degree

### Degree by Degree

**$\ell = 0$: The Constant (1 function)**

$$Y_0^0(\theta, \phi) = \frac{1}{2\sqrt{\pi}} \approx 0.282$$

Just a constant over the whole sphere. This is the "DC component" — the average value.

*Looks like*: A uniform sphere, same brightness everywhere.

**$\ell = 1$: Three "Dipoles" (3 functions)**

$$Y_1^{-1} \propto \sin\theta \sin\phi \quad (y\text{-direction})$$
$$Y_1^{0} \propto \cos\theta \quad (z\text{-direction})$$
$$Y_1^{1} \propto \sin\theta \cos\phi \quad (x\text{-direction})$$

These are just the x, y, z components of the unit vector! They split the sphere into two hemispheres: positive on one side, negative on the other.

*Looks like*: A sphere that's bright on one side and dark on the other (a dipole).

**$\ell = 2$: Five "Quadrupoles" (5 functions)**

These have four lobes — positive and negative regions alternating. They correspond to the five independent components of a traceless symmetric 3×3 matrix.

*Looks like*: More complex patterns — cloverleaf shapes, dumbbell shapes with a band around the equator.

**General pattern**: Degree-$\ell$ harmonics have $\ell$ nodal lines (lines where they're zero), dividing the sphere into regions of alternating sign. Higher $\ell$ = more detailed, finer spatial resolution on the sphere.

### A Visual Table

```
ℓ=0:  ( )         1 function,   smooth/constant
ℓ=1:  (-)/(+)     3 functions,  dipole patterns
ℓ=2:  (-)(+)(-)   5 functions,  quadrupole patterns
ℓ=3:  (-)...(+)   7 functions,  octupole patterns
```

Total up to degree $L$: $(L+1)^2$ functions.
- Up to $L=0$: 1 function (just scalars)
- Up to $L=1$: 4 functions (scalar + vector)
- Up to $L=2$: 9 functions (scalar + vector + quadrupole)
- Up to $L=3$: 16 functions

---

## 4.4 The Magic Property: How Spherical Harmonics Rotate

Here is the KEY property that connects spherical harmonics to representation theory:

> **When you rotate the sphere by $R$, spherical harmonics of degree $\ell$ mix ONLY with other harmonics of the same degree $\ell$.**

Formally:
$$Y_\ell^m(R^{-1}\hat{n}) = \sum_{m'=-\ell}^{\ell} D^{(\ell)}_{m'm}(R) \, Y_\ell^{m'}(\hat{n})$$

The matrix $D^{(\ell)}(R)$ is the Wigner D-matrix from Chapter 3!

### Why This Is Amazing

This means:
1. The $2\ell+1$ spherical harmonics of degree $\ell$ form a **basis for the type-$\ell$ irreducible representation** of SO(3)
2. Rotating the sphere is equivalent to multiplying the harmonic coefficients by the Wigner D-matrix
3. **Different degrees never mix** — just like different frequencies in Fourier analysis

### Analogy with Fourier Series

| Fourier Series on Circle | Spherical Harmonics on Sphere |
|-------------------------|------------------------------|
| Frequency $n$ | Degree $\ell$ |
| $\{\cos(nx), \sin(nx)\}$ — 2 functions | $\{Y_\ell^m\}_{m=-\ell}^{\ell}$ — $2\ell+1$ functions |
| Shifting by $\phi$ mixes $\cos$ and $\sin$ of SAME $n$ | Rotating mixes harmonics of SAME $\ell$ |
| Fourier coefficients $a_n, b_n$ | Harmonic coefficients $f_\ell^m$ |
| $e^{in\phi}$ | $D^{(\ell)}(R)$ |

---

## 4.5 Spherical Harmonic Expansion

Any (square-integrable) function on the sphere can be expanded as:

$$f(\hat{n}) = \sum_{\ell=0}^{\infty} \sum_{m=-\ell}^{\ell} f_\ell^m \, Y_\ell^m(\hat{n})$$

where the coefficients are:

$$f_\ell^m = \int_{S^2} f(\hat{n}) \, Y_\ell^m(\hat{n}) \, d\Omega$$

In practice, we truncate at some maximum degree $L_{\max}$:

$$f(\hat{n}) \approx \sum_{\ell=0}^{L_{\max}} \sum_{m=-\ell}^{\ell} f_\ell^m \, Y_\ell^m(\hat{n})$$

This gives us $(L_{\max}+1)^2$ coefficients. For this project:
- $L_{\max} = 1$: 4 coefficients (scalar + 3D vector) — fast, captures direction
- $L_{\max} = 2$: 9 coefficients (+ 5 quadrupole) — good balance
- $L_{\max} = 3$: 16 coefficients — more detail, more expensive

---

## 4.6 Connection to This Project: Ray Directions

In the 3D reconstruction task, each pixel $(u, v)$ in a camera image has an associated **ray direction** $\hat{\mathbf{d}} \in S^2$ — the direction that the camera is looking through that pixel.

When the camera rotates by $R$, ALL ray directions rotate: $\hat{\mathbf{d}} \mapsto R\hat{\mathbf{d}}$.

Using spherical harmonics, we can represent each ray direction as a vector of coefficients. For a unit vector $\hat{\mathbf{d}}$:

- $Y_0^0(\hat{\mathbf{d}}) = \frac{1}{2\sqrt{\pi}}$ (constant — not very useful)
- $Y_1^m(\hat{\mathbf{d}}) \propto$ the x, y, z components of $\hat{\mathbf{d}}$ (this IS the direction!)
- $Y_2^m(\hat{\mathbf{d}})$: captures quadratic information about the direction

**The lifting module** in the architecture takes a ray direction $\hat{\mathbf{d}} \in S^2$ and computes $Y_\ell^m(\hat{\mathbf{d}})$ for $\ell = 0, 1, \ldots, L_{\max}$. This gives us a vector of $(L_{\max}+1)^2$ numbers that:
1. Completely encodes the direction
2. Transforms correctly under rotation (via the Wigner D-matrices)
3. Provides a natural "geometric context" for the equivariant transformer

---

## 4.7 The Orthogonality Relation

Spherical harmonics are **orthonormal**:

$$\int_{S^2} Y_{\ell_1}^{m_1}(\hat{n}) \, Y_{\ell_2}^{m_2}(\hat{n}) \, d\Omega = \delta_{\ell_1 \ell_2} \delta_{m_1 m_2}$$

where $\delta$ is the Kronecker delta (1 if equal, 0 otherwise).

This means:
- Different harmonics are "perpendicular" — they carry independent information
- The expansion coefficients $f_\ell^m$ are uniquely determined
- We can project onto any harmonic by integrating (inner product)

---

## 4.8 Real vs. Complex Spherical Harmonics

A technical note: spherical harmonics come in two flavors.

**Complex spherical harmonics**: The "natural" form, involving $e^{im\phi}$. These are eigenfunctions of the angular momentum operator $L_z$.

**Real spherical harmonics**: Linear combinations of the complex ones, using $\cos(m\phi)$ and $\sin(m\phi)$ instead of $e^{im\phi}$. These are real-valued, which is what we want for neural networks processing real numbers.

This project uses **real** spherical harmonics. The Wigner D-matrices in the real basis are real orthogonal matrices (not complex unitary ones). Libraries like `e3nn` use real spherical harmonics by default.

---

## 4.9 Spherical Harmonics as Position Encoding

Here's an elegant insight: spherical harmonics serve as the **geometric analogue of sinusoidal positional encoding** in transformers.

In standard transformers:
- Position on a line is encoded by $\{\sin(n\omega x), \cos(n\omega x)\}$ — Fourier basis on $\mathbb{R}$
- These let the model distinguish different positions

In equivariant transformers:
- Direction on a sphere is encoded by $\{Y_\ell^m(\hat{\mathbf{d}})\}$ — spherical harmonic basis on $S^2$
- These let the model distinguish different viewing directions
- **Bonus**: they transform correctly under rotation, unlike standard positional encodings

---

## 4.10 Summary

| Concept | What It Is | Analogy |
|---------|------------|---------|
| Spherical harmonics $Y_\ell^m$ | Basis functions on the sphere | Sine/cosine on a circle |
| Degree $\ell$ | "Frequency" on the sphere | Fourier frequency $n$ |
| Order $m \in \{-\ell, \ldots, \ell\}$ | Component within a degree | $\sin$ vs. $\cos$ at frequency $n$ |
| $(L_{\max}+1)^2$ | Total number of harmonics up to degree $L$ | Bandwidth of the signal |
| Rotation property | Same-degree harmonics mix, different don't | Same-frequency Fourier modes mix under shift |
| Harmonic expansion | Any function = sum of harmonics | Fourier series |

**Key takeaway**: Spherical harmonics are the "natural language" for talking about functions on the sphere. They diagonalize the action of rotations — each degree $\ell$ gives you an independent, well-behaved piece that transforms by the Wigner D-matrix. This is why they're the building blocks of equivariant neural networks.

**Next**: How do we multiply two spherical harmonics (or combine two type-$\ell$ features)? That's the Clebsch-Gordan decomposition.
