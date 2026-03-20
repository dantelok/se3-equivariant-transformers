# Chapter 2: Lie Groups and Lie Algebras — Doing Calculus on Rotations

## The Problem

You know how to add two vectors: $\mathbf{v}_1 + \mathbf{v}_2$. You know how to scale a vector: $2\mathbf{v}$. You know how to take derivatives of vector-valued functions. Vectors live in a nice, flat **linear** space where all of this works.

But rotations DON'T live in a flat space. You can't just "add" two rotation matrices and get another rotation:

$$R_1 + R_2 \neq \text{a rotation matrix (in general)}$$

Try it: $I + I = 2I$, and $2I$ is NOT a rotation (its determinant is 8, not 1).

So how do we do calculus — optimization, gradient descent, measuring distances — on the space of rotations? This is the question that **Lie theory** answers.

---

## 2.1 Lie Groups: Groups That Are Also Smooth Surfaces

A **Lie group** is a group that is also a smooth manifold (a "smooth surface" that might be curved, like the surface of a sphere), where the group operations (multiplication and inversion) are smooth.

### What's a Manifold? (Quick Version)

A **manifold** is a space that *locally* looks like flat Euclidean space $\mathbb{R}^n$, even if globally it's curved.

**Example**: The surface of the Earth is a 2D manifold. If you're standing in a field, the ground looks flat ($\mathbb{R}^2$). But globally, the Earth is a sphere. The key property: at every point, you can draw a flat map of the neighborhood.

**SO(3) as a manifold**: SO(3) is a 3-dimensional manifold. At any rotation $R$, the "neighborhood" of nearby rotations looks like $\mathbb{R}^3$. You need 3 numbers to parameterize small rotations near $R$ — these could be 3 small angles, for instance.

### The Big Picture

```
Lie Group (curved)          Lie Algebra (flat)
    SO(3)          <----->      so(3) ≅ ℝ³

 Curved surface              Tangent plane at identity
 where rotations live        where we can do linear algebra

      exp →                    ← log
```

The genius of Lie theory: **translate hard problems on the curved group into easy problems on the flat tangent space**, solve them there, then map back.

---

## 2.2 The Lie Algebra: The Tangent Space at the Identity

### Tangent Vectors on a Curve

Imagine you're at the identity rotation $I$ (no rotation at all) and you start rotating. The direction you start rotating in — that's a tangent vector at $I$.

**Formally**: Consider a smooth curve of rotations $R(t)$ with $R(0) = I$. The tangent vector (velocity) at $t = 0$ is:

$$X = \frac{d}{dt}\bigg|_{t=0} R(t)$$

The collection of ALL such tangent vectors forms a vector space called the **Lie algebra**, denoted $\mathfrak{g}$.

### so(3): The Lie Algebra of Rotations

Since $R(t) \in \text{SO}(3)$ means $R(t)^T R(t) = I$, let's differentiate both sides at $t = 0$:

$$\frac{d}{dt}[R(t)^T R(t)] = \dot{R}^T R + R^T \dot{R} = 0$$

At $t = 0$, $R = I$, so $X^T + X = 0$. This means $X$ is **skew-symmetric**: $X^T = -X$.

**The Lie algebra $\mathfrak{so}(3)$** consists of all 3×3 skew-symmetric matrices:

$$\mathfrak{so}(3) = \{X \in \mathbb{R}^{3 \times 3} : X^T = -X\}$$

A general element looks like:
$$X = \begin{pmatrix} 0 & -\omega_3 & \omega_2 \\ \omega_3 & 0 & -\omega_1 \\ -\omega_2 & \omega_1 & 0 \end{pmatrix}$$

This is completely determined by 3 numbers $(\omega_1, \omega_2, \omega_3)$, so $\mathfrak{so}(3) \cong \mathbb{R}^3$ as a vector space. That's why SO(3) is 3-dimensional!

### The Hat Map: Converting Vectors to Skew Matrices

The **hat map** $\hat{\cdot}: \mathbb{R}^3 \to \mathfrak{so}(3)$ converts a 3D vector to a skew-symmetric matrix:

$$\hat{\omega} = \begin{pmatrix} 0 & -\omega_3 & \omega_2 \\ \omega_3 & 0 & -\omega_1 \\ -\omega_2 & \omega_1 & 0 \end{pmatrix}$$

**Fun fact**: $\hat{\omega} \mathbf{v} = \omega \times \mathbf{v}$ (cross product!). So the skew-symmetric matrix IS the cross product operator.

### The Lie Bracket

The Lie algebra has an extra operation called the **Lie bracket**: $[X, Y] = XY - YX$ (the matrix commutator).

For $\mathfrak{so}(3)$: $[\hat{\omega}_1, \hat{\omega}_2] = \widehat{\omega_1 \times \omega_2}$

The Lie bracket is the cross product! This is a beautiful correspondence.

**Physical meaning**: The Lie bracket measures "how much two rotations fail to commute." If you rotate a tiny bit around x, then a tiny bit around y, versus y then x — the difference is a tiny rotation around z. That's $[J_x, J_y] = J_z$ (the angular momentum commutation relations from physics).

---

## 2.3 The Exponential Map: From Algebra to Group

The **exponential map** $\exp: \mathfrak{g} \to G$ converts a Lie algebra element (a "direction to rotate") into an actual rotation.

### Matrix Exponential

For a matrix $X$, the matrix exponential is defined by the power series (just like the scalar exponential!):

$$e^X = I + X + \frac{X^2}{2!} + \frac{X^3}{3!} + \cdots$$

**Key property**: If $X \in \mathfrak{so}(3)$ (skew-symmetric), then $e^X \in \text{SO}(3)$ (a rotation). The tangent direction $X$ gets "exponentiated" into a finite rotation.

### Rodrigues' Formula: A Closed Form!

For SO(3), we don't need the infinite series. There's a beautiful closed-form formula. Given $\omega \in \mathbb{R}^3$ with $\theta = \|\omega\|$ (the rotation angle) and $\hat{n} = \omega / \theta$ (the rotation axis):

$$\exp(\hat{\omega}) = I + \frac{\sin\theta}{\theta}\hat{\omega} + \frac{1 - \cos\theta}{\theta^2}\hat{\omega}^2$$

**What this says**: To rotate by angle $\theta$ around axis $\hat{n}$, take the vector $\omega = \theta \hat{n} \in \mathbb{R}^3$, apply the hat map to get $\hat{\omega}$, then plug into Rodrigues' formula. Done!

### An Analogy

Think of it like this:
- The Lie algebra is like **velocity** (a direction and speed)
- The Lie group is like **position**
- The exponential map is like **"travel in this direction for 1 second"**

If your velocity is $\omega = (\pi/2, 0, 0)$, the exponential gives you a rotation of 90° around the x-axis — that's where you "end up" after traveling in that direction.

### The Logarithmic Map: Going Back

The inverse of the exponential is the **logarithm** $\log: G \to \mathfrak{g}$ (defined near the identity):

For $R \in \text{SO}(3)$:
1. Compute the rotation angle: $\theta = \arccos\left(\frac{\text{tr}(R) - 1}{2}\right)$
2. Extract the skew-symmetric matrix: $\log(R) = \frac{\theta}{2\sin\theta}(R - R^T)$

This maps a rotation back to the tangent space, where we can do linear algebra.

---

## 2.4 se(3): The Lie Algebra of Rigid Motions

The Lie algebra of SE(3) consists of 4×4 matrices:

$$\mathfrak{se}(3) = \left\{ \begin{pmatrix} \hat{\omega} & v \\ 0 & 0 \end{pmatrix} : \hat{\omega} \in \mathfrak{so}(3), v \in \mathbb{R}^3 \right\}$$

An element is determined by 6 numbers: a **twist** $\xi = (\omega, v)$ where:
- $\omega \in \mathbb{R}^3$ is the rotational velocity
- $v \in \mathbb{R}^3$ is the translational velocity

This makes physical sense: a rigid body motion has both angular velocity and linear velocity.

---

## 2.5 Why All This Matters: Distances on Groups

Here's the payoff. We want to measure "how different are two rotations $R_1$ and $R_2$?"

### The Wrong Way (What Current Models Do)

Treat rotation matrices as plain 3×3 arrays of numbers and compute:
$$d_{\text{wrong}}(R_1, R_2) = \|R_1 - R_2\|_F$$

This is the **Frobenius norm** (just treat the matrix as a 9D vector and compute Euclidean distance). It works okay but doesn't respect the geometry of rotations.

### The Right Way (Geodesic Distance)

Use the logarithmic map to find the "shortest rotation" between $R_1$ and $R_2$:

$$d_{\text{geodesic}}(R_1, R_2) = \|\log(R_1^T R_2)\| = \theta$$

where $\theta$ is the angle of the relative rotation $R_1^T R_2$. This is the **geodesic distance** — the length of the shortest path on the rotation manifold connecting $R_1$ and $R_2$.

### A Concrete Example

Consider two rotations:
- $R_1$ = rotation by 170° around z-axis
- $R_2$ = rotation by 190° around z-axis

**Frobenius distance**: These matrices are "far apart" in $\mathbb{R}^{9}$ because $\cos(170°) \approx -0.98$ and $\cos(190°) \approx -0.98$ but the sine terms flip sign.

**Geodesic distance**: The relative rotation $R_1^T R_2$ is just a 20° rotation. So $d_{\text{geo}} = 20° \approx 0.35$ rad. This correctly captures that the two rotations are close!

### Why This Matters for Training Neural Networks

When you train a neural network to predict camera rotations, the **loss function** measures how "wrong" the prediction is. If you use the wrong distance metric:

- The gradients point in the wrong direction
- Small rotations and large rotations are weighted incorrectly
- The network has to learn the geometry of rotations from data instead of having it built in

The geodesic distance gives you geometrically correct gradients for free.

---

## 2.6 Summary

| Concept | What It Is | Intuition |
|---------|------------|-----------|
| Lie group | Smooth group (like SO(3)) | The curved space where rotations live |
| Lie algebra | Tangent space at identity | The flat space where we do calculus |
| Exponential map | $\mathfrak{g} \to G$ | "Travel in this direction" — turns velocity into position |
| Logarithmic map | $G \to \mathfrak{g}$ | "How to get there" — turns position into velocity |
| Rodrigues' formula | Closed form for $\exp$ on SO(3) | Efficient rotation from axis-angle |
| Geodesic distance | $d(R_1, R_2) = \|\log(R_1^T R_2)\|$ | The "true" distance between rotations |
| Twist $(\omega, v)$ | Element of $\mathfrak{se}(3)$ | Angular + linear velocity of a rigid body |

**Key takeaway**: Lie theory lets us treat the curved world of rotations as if it were flat (locally), do calculus there, and map back. This is essential for defining proper loss functions and building geometrically correct neural networks.

**Next**: How do groups act on vectors? That's representation theory.
