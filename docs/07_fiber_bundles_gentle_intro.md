# Chapter 7: Fiber Bundles — When "Geometric Data" Lives on Curved Spaces

## Warning: This Is the Advanced Chapter

Fiber bundles are a topic from differential geometry typically taught in graduate mathematics or theoretical physics courses. You do NOT need to master this chapter to understand or implement most of this project. It becomes relevant in **Phase 5** (gauge-equivariant ray prediction), which is the most ambitious part of the roadmap.

Think of this chapter as planting seeds. The ideas will grow clearer as you work through the project.

---

## 7.1 The Motivating Question

At every pixel in a camera image, there's a ray direction $\hat{\mathbf{d}} \in S^2$. The neural network predicts these ray directions. Simple enough, right?

But there's a subtlety. The ray direction at a pixel depends on:
1. **The camera's orientation** (extrinsic: where the camera is pointing)
2. **The camera's lens** (intrinsic: how pixels map to rays)

When we rotate the camera (change the extrinsics), ALL ray directions rotate by the same $R$. But when we change the lens (change the intrinsics), the mapping from pixels to rays changes in a pixel-dependent way.

These two kinds of changes are fundamentally different:
- Rotation: a **global** symmetry (same $R$ everywhere)
- Lens change: a **local** gauge transformation (different at each pixel)

**Fiber bundles** are the mathematical framework for handling data that has this kind of "local + global" structure.

---

## 7.2 The Simplest Example: The Möbius Strip

Before defining fiber bundles formally, let's build intuition with the simplest non-trivial example.

### The Cylinder (Trivial Bundle)

Take a circle $S^1$ and at every point, attach a line segment $[-1, 1]$. The result is a cylinder:

$$\text{Cylinder} = S^1 \times [-1, 1]$$

At every point of the circle, you have a "fiber" (the line segment). The whole thing is just a product — nothing surprising.

### The Möbius Strip (Non-Trivial Bundle)

Now do the same thing, but with a TWIST: as you go around the circle, the line segment gradually rotates, so when you get back to the start, it's flipped.

The Möbius strip is LOCALLY a product (any small piece looks like a rectangle), but GLOBALLY it's twisted — you can't consistently assign "up" and "down" across the whole strip.

### The Bundle Vocabulary

| Term | In the Möbius example | General meaning |
|------|----------------------|-----------------|
| **Base space** $B$ | The circle $S^1$ | The space you're moving around on |
| **Fiber** $F$ | The line segment $[-1, 1]$ | The data attached at each point |
| **Total space** $E$ | The Möbius strip | Everything put together |
| **Projection** $\pi: E \to B$ | "Which point of the circle are you above?" | Maps total space → base |
| **Section** | A curve on the strip, one point per fiber | A choice of data at each base point |
| **Trivial bundle** | Cylinder (no twist) | $E = B \times F$ globally |
| **Non-trivial bundle** | Möbius strip (twist!) | $E \neq B \times F$ globally |

---

## 7.3 Fiber Bundles: The General Idea

A **fiber bundle** is a space $E$ (total space) that:
1. Has a "base space" $B$ underneath it
2. Above each point $b \in B$, there's a copy of the "fiber" $F$
3. **Locally**, $E$ looks like $B \times F$ (a product)
4. **Globally**, there might be twists

**Formal definition**: A fiber bundle $(E, B, \pi, F)$ consists of:
- Total space $E$
- Base space $B$
- Projection $\pi: E \to B$ (surjective)
- Typical fiber $F$
- For every $b \in B$, there's a neighborhood $U$ where $\pi^{-1}(U) \cong U \times F$

---

## 7.4 How This Applies to Camera Ray Maps

### The Setup

- **Base space** $B$: The image domain (the grid of pixels) $\mathcal{I} = \{1, \ldots, H\} \times \{1, \ldots, W\}$
- **Fiber** at each pixel: $S^2$ (the sphere of possible ray directions)
- **Total space**: All possible assignments of ray directions to pixels
- **Section** (what the network predicts): A specific ray direction at each pixel — the ray map $\hat{\mathbf{d}}: \mathcal{I} \to S^2$

### Why It's a Bundle and Not Just a Product

For a fixed camera with fixed intrinsics, the ray map IS just a map $\mathcal{I} \to S^2$, and the bundle is trivial.

But when we consider how the ray map CHANGES under camera transformations, the bundle structure becomes important:

- **Camera rotation** $R$: $\hat{\mathbf{d}}_p \mapsto R\hat{\mathbf{d}}_p$ for ALL pixels $p$. This is a GLOBAL action — same $R$ everywhere. This is the symmetry our equivariant network handles.

- **Change of intrinsics** $K \to K'$: The mapping from pixels to rays changes differently at each pixel. This is a LOCAL (gauge) transformation.

---

## 7.5 Principal Bundles and Gauge Transformations

### Principal Bundles

A **principal $G$-bundle** is a fiber bundle where the fiber IS the group $G$ itself. Think of it as "at every point of the base space, there's a copy of the group."

**Example: The Frame Bundle**

At each pixel $p$ of an image, you can define a local "frame" — a coordinate system for interpreting directions. The collection of all possible frames at all pixels forms the **frame bundle**.

- At pixel $p$, the frame is determined by the camera intrinsics and the pixel location
- Changing the camera intrinsics changes the frame — this is a **gauge transformation**

### Gauge Transformations

A **gauge transformation** is a point-dependent change of reference frame. It's like changing your coordinate system differently at each point in space.

**Key distinction**:
| | Global symmetry | Gauge symmetry |
|---|----------------|----------------|
| What changes | Same transformation everywhere | Different transformation at each point |
| Example | Rotate entire scene by $R$ | Change camera lens |
| Math | Group action $g \cdot x$ | Section of a principal bundle |
| In this project | SO(3) equivariance (Phases 1-4) | Gauge equivariance (Phase 5) |

### Why Gauge Equivariance Matters

If your network is only equivariant under global rotations but not under gauge transformations, it might produce different predictions depending on how pixel coordinates map to rays. Gauge equivariance ensures that the network's predictions depend only on the actual 3D geometry, not on the arbitrary choice of pixel coordinates or camera intrinsics.

---

## 7.6 Associated Bundles: Where Steerable Features Live

Here's where representation theory meets fiber bundles.

Given:
- A principal $G$-bundle $P$ (like the frame bundle)
- A representation $\rho: G \to GL(V)$ (like the type-$\ell$ irrep)

We can construct the **associated vector bundle**: $E = P \times_\rho V$.

**What this means intuitively**: At each point of the base space, we attach a copy of $V$, but the identification between nearby copies depends on the frame (via the representation $\rho$).

**Punchline**: A **steerable feature field of type $\ell$** (like the features in our equivariant network) is mathematically a **section of the associated bundle** constructed from the frame bundle and the type-$\ell$ irrep.

This is the formal justification for why steerable features transform the way they do — it's not just a convention, it's forced by the geometry of the bundle.

---

## 7.7 Connections: Parallel Transport and Covariant Derivatives

When you have a fiber bundle, there's a question: how do you compare data in the fibers at DIFFERENT points?

If you have a temperature (scalar) at point A and a temperature at point B, you can just subtract them. But if you have a VECTOR at point A and a vector at point B, you first need to "transport" one vector to the other point's frame before comparing. On a curved space, this transport depends on the PATH you take!

A **connection** tells you how to parallel-transport data along paths. The **covariant derivative** is the infinitesimal version — it measures how a section changes while accounting for the changing frame.

**For this project**: The covariant derivative appears in Phase 5 when we want to predict ray fields that change smoothly across the image while respecting the bundle structure. But this is advanced material — the project starts with the simpler global equivariance (Phases 1-4).

---

## 7.8 The Practical Takeaway

For the first 6-7 months of the project (Phases 1-4), you only need to understand **global SO(3) equivariance** — everything transforms the same way everywhere. This is captured by steerable features and CG products from Chapters 3-6.

Fiber bundles become relevant in Phase 5 (month 7+), when you want to handle:
- Different cameras with different intrinsics in the same scene
- Gauge equivariance of the ray prediction head
- Formal mathematical correctness of the entire pipeline

**The design strategy** in the roadmap is clean: separate the two concerns:
1. **Global rotation equivariance** (SO(3)): Handled by the equivariant transformer
2. **Local gauge structure** (camera intrinsics): Handled by the DPT head with camera conditioning

---

## 7.9 Summary

| Concept | Intuition | When You Need It |
|---------|-----------|-----------------|
| Fiber bundle | Data attached to each point of a space | Phase 5+ |
| Base space | The image pixel grid | Always |
| Fiber | The sphere of directions $S^2$ | When thinking about ray maps |
| Section | A ray direction at each pixel | What the network predicts |
| Principal bundle | A "frame" at each point | Phase 5 |
| Gauge transformation | Point-dependent change of frame | Phase 5 |
| Associated bundle | Steerable features = sections of this | Conceptual understanding |
| Connection | How to compare data at different points | Phase 5+ |
| Trivial vs. non-trivial | Product vs. twisted | Understanding when gauge matters |

**Key takeaway**: Fiber bundles formalize the idea that geometric data (like ray directions) lives on curved spaces with local structure. For most of this project, you only need global equivariance. Gauge equivariance (the full fiber bundle story) is the advanced extension in Phase 5.

**Next**: The thinking guide — why this project makes sense and how to develop research taste.
