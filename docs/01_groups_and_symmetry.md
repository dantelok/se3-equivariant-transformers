# Chapter 1: Groups and Symmetry — The Language of "Sameness Under Change"

## Why Should You Care?

Imagine you take a photo of a coffee mug on a table. Now someone rotates the entire table by 90 degrees and you take another photo. The mug hasn't changed — it's the same mug, same shape, same color. But a standard neural network might give you completely different outputs for these two photos, because it doesn't "know" that rotation doesn't change the object.

**This project is about building neural networks that understand rotation the way you do** — automatically, without needing to see every possible angle during training.

The mathematical language for talking about "transformations that preserve something" is **group theory**. Let's build it from scratch.

---

## 1.1 What Is a Group?

A **group** is a set of transformations (or actions) that you can combine, undo, and that include "doing nothing."

**Formal definition.** A group $(G, \cdot)$ is a set $G$ with an operation $\cdot$ satisfying:

1. **Closure**: If $a, b \in G$, then $a \cdot b \in G$. (Combining two transformations gives another transformation.)
2. **Associativity**: $(a \cdot b) \cdot c = a \cdot (b \cdot c)$. (The order of combining doesn't matter — but note: $a \cdot b$ might not equal $b \cdot a$!)
3. **Identity**: There exists $e \in G$ such that $e \cdot a = a \cdot e = a$. (There's a "do nothing" transformation.)
4. **Inverse**: For every $a \in G$, there exists $a^{-1}$ such that $a \cdot a^{-1} = e$. (Every transformation can be undone.)

### Everyday Examples

| Group | Elements | Operation | Identity | Inverse |
|-------|----------|-----------|----------|---------|
| Integers $(\mathbb{Z}, +)$ | ..., -2, -1, 0, 1, 2, ... | Addition | 0 | $-n$ |
| Clock arithmetic $(\mathbb{Z}_{12}, +)$ | 0, 1, 2, ..., 11 | Addition mod 12 | 0 | $12 - n$ |
| Rotations of a square | 0°, 90°, 180°, 270° | Composition | 0° rotation | Rotate the other way |
| Permutations of 3 objects | All shuffles of {1,2,3} | Composition | Don't shuffle | Undo the shuffle |

### The Key Insight

Groups capture **symmetry**. When we say "a square has 4-fold rotational symmetry," we mean: the group of rotations $\{0°, 90°, 180°, 270°\}$ leaves the square looking the same. When we say "a circle has continuous rotational symmetry," we mean: the group of ALL rotations (any angle) leaves the circle looking the same.

---

## 1.2 The Groups That Matter for 3D Vision

### SO(3) — The Rotation Group

**What it is**: All possible rotations in 3D space.

**Notation**: SO(3) stands for "**S**pecial **O**rthogonal group in **3** dimensions."
- "Orthogonal" means the transformation preserves lengths and angles
- "Special" means it preserves orientation (no mirror reflections — only proper rotations)

**As matrices**: A 3D rotation can be represented as a 3×3 matrix $R$ satisfying:
$$R^T R = I \quad \text{(orthogonal: preserves lengths)}$$
$$\det(R) = +1 \quad \text{(special: no reflections)}$$

**Example**: Rotation by angle $\theta$ around the z-axis:
$$R_z(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{pmatrix}$$

You can verify: $R_z(\theta)^T R_z(\theta) = I$ and $\det(R_z(\theta)) = 1$.

**Key properties**:
- SO(3) is **3-dimensional** — you need 3 numbers to specify a rotation (e.g., 3 Euler angles, or an axis + angle)
- SO(3) is **non-commutative**: rotating first around x, then around y, gives a different result than y then x. Try it with your phone!
- SO(3) is **compact**: rotations are bounded (you can't rotate "to infinity")
- SO(3) is **connected**: you can smoothly go from any rotation to any other

### Why SO(3) Matters for This Project

Camera orientations ARE elements of SO(3). When a camera is pointing in some direction, that direction is described by a rotation matrix. The set of all possible camera orientations is exactly SO(3).

### SE(3) — The Rigid Motion Group

**What it is**: All possible rotations AND translations in 3D.

If SO(3) describes "which way is the camera pointing?", then SE(3) describes "where is the camera, and which way is it pointing?"

**As matrices**: We use a neat trick called **homogeneous coordinates**. A rigid motion $(R, t)$ where $R$ is a rotation and $t$ is a translation becomes:

$$g = \begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix} \in \mathbb{R}^{4 \times 4}$$

This acts on a 3D point $\mathbf{p}$ (written as $(\mathbf{p}, 1)^T$ in homogeneous coordinates) as:
$$\begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix} \begin{pmatrix} \mathbf{p} \\ 1 \end{pmatrix} = \begin{pmatrix} R\mathbf{p} + t \\ 1 \end{pmatrix}$$

This is just "$\text{rotate, then translate}$" — a rigid motion!

**The semidirect product**: SE(3) = SO(3) $\ltimes$ $\mathbb{R}^3$. The funny symbol $\ltimes$ means "semidirect product." It tells you that:
- There's a rotation part (SO(3)) and a translation part ($\mathbb{R}^3$)
- They combine, but NOT independently — the rotation part affects how translations compose

**Concretely**: If you do rigid motion $(R_1, t_1)$ followed by $(R_2, t_2)$:
$$(R_2, t_2) \cdot (R_1, t_1) = (R_2 R_1, \; R_2 t_1 + t_2)$$

Notice the $R_2 t_1$ term — the second rotation rotates the first translation. That's the "semi" in semidirect product.

**Key properties**:
- SE(3) is **6-dimensional** (3 for rotation + 3 for translation)
- SE(3) is **not compact** (you can translate to infinity)

### SU(2) — The "Double Cover" of Rotations (Quaternions!)

Here's something subtle and beautiful. Consider unit quaternions:
$$q = a + bi + cj + dk, \quad |q|^2 = a^2 + b^2 + c^2 + d^2 = 1$$

These form a group called SU(2), which lives on the 3-sphere $S^3$ (a sphere in 4D).

**The magic**: Every unit quaternion determines a 3D rotation. But here's the twist — both $q$ and $-q$ give the SAME rotation! This is like how on a Möbius strip, going around once brings you to the "other side" of the strip, and you need to go around twice to get back to where you started.

Mathematically: there's a 2-to-1 map $\pi: \text{SU}(2) \to \text{SO}(3)$ with $\pi(q) = \pi(-q)$.

**Why this matters for the project**: MapAnything (one of the baseline models) predicts camera rotations as quaternions. Their loss function uses:
$$\mathcal{L} = \min(\|q_{\text{pred}} - q_{\text{true}}\|, \|q_{\text{pred}} + q_{\text{true}}\|)$$

The $\min$ with $+q$ and $-q$ is EXACTLY because of this double cover — both quaternions represent the same rotation, so you need to account for that. If you don't understand the group theory, this loss looks like a mysterious hack. With group theory, it's obvious and necessary.

### S² — The Sphere (Where Ray Directions Live)

$S^2$ is the ordinary 2D sphere — the surface of a ball in 3D:
$$S^2 = \{\mathbf{x} \in \mathbb{R}^3 : \|\mathbf{x}\| = 1\}$$

This is where ray directions live. Each pixel in a camera image corresponds to a ray shooting out from the camera center. The direction of that ray is a unit vector — a point on $S^2$.

$S^2$ is a **homogeneous space** of SO(3), meaning: SO(3) acts on $S^2$ (rotations rotate directions), and you can reach any direction from any other direction by some rotation.

---

## 1.3 Symmetry = Things That Don't Change

The deep idea behind this entire project:

> **A 3D reconstruction problem has SE(3) symmetry.** If you rigidly move the entire world (all objects AND all cameras) by the same rigid motion, the reconstruction should transform in the same way.

Think of it this way: if an alien picks up the entire Earth and rotates it, every camera sees exactly the same thing (relative to the objects) — nothing has changed from the perspective of reconstruction. The only difference is that the coordinate system has rotated.

Current neural networks DON'T respect this symmetry. They treat the x, y, z axes as special directions. Rotate the scene and you might get a completely different reconstruction. That's like a calculator giving different answers depending on which direction you hold it — nonsensical!

---

## 1.4 Summary

| Concept | Intuition | Why It Matters |
|---------|-----------|----------------|
| Group | A set of reversible transformations | Formalizes what "symmetry" means |
| SO(3) | All 3D rotations | Camera orientations, scene rotations |
| SE(3) | All rigid motions (rotate + translate) | Camera poses, scene transformations |
| SU(2) | Unit quaternions (double cover of SO(3)) | Why quaternion losses need the min(+q, -q) trick |
| S² | Unit sphere | Where ray/viewing directions live |
| Symmetry | "Same answer despite transformation" | The fundamental property we want our network to have |

**Next**: How do we do calculus on these groups? That's where Lie algebras come in.
