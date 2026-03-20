# Chapter 5: Clebsch-Gordan Decomposition — How to Multiply Geometric Features

## The Problem

You now know that:
- Type-0 features (scalars) don't change under rotation
- Type-1 features (vectors) rotate by $R$
- Type-2 features (quadrupoles) rotate by $D^{(2)}(R)$

And Schur's lemma says you can't linearly mix different types. So how do we do anything NONLINEAR? How do we combine a vector with another vector, or a scalar with a vector? Linear layers alone aren't enough — we need multiplication/interaction.

The answer: the **Clebsch-Gordan (CG) tensor product** — the mathematically unique way to multiply two steerable features while maintaining equivariance.

---

## 5.1 Starting Simple: What Happens When You Multiply Two Vectors?

Take two 3D vectors $\mathbf{a}$ and $\mathbf{b}$ (both type-1). There are several natural things you can compute from them:

1. **Dot product**: $\mathbf{a} \cdot \mathbf{b} = a_x b_x + a_y b_y + a_z b_z$ — a **scalar** (type-0!)
2. **Cross product**: $\mathbf{a} \times \mathbf{b}$ — a **vector** (type-1!)
3. **Symmetric traceless outer product**: $\frac{1}{2}(a_i b_j + a_j b_i) - \frac{1}{3}\delta_{ij}(\mathbf{a} \cdot \mathbf{b})$ — a **5-component object** (type-2!)

So from two type-1 features, we got type-0, type-1, AND type-2 outputs. The $3 \times 3 = 9$ components of the "product" decompose as $1 + 3 + 5 = 9$.

This is NOT a coincidence. It IS the Clebsch-Gordan decomposition!

---

## 5.2 The CG Decomposition: The General Rule

When you take the "tensor product" of a type-$\ell_1$ irrep and a type-$\ell_2$ irrep, the result decomposes into irreps according to:

$$D^{(\ell_1)} \otimes D^{(\ell_2)} = \bigoplus_{\ell = |\ell_1 - \ell_2|}^{\ell_1 + \ell_2} D^{(\ell)}$$

The output types range from $|\ell_1 - \ell_2|$ to $\ell_1 + \ell_2$, in integer steps.

### Examples

**Two vectors** ($\ell_1 = 1, \ell_2 = 1$):
$$D^{(1)} \otimes D^{(1)} = D^{(0)} \oplus D^{(1)} \oplus D^{(2)}$$
Output types: 0, 1, 2. Dimensions: 1 + 3 + 5 = 9 = 3 × 3. Check!

**A vector and a scalar** ($\ell_1 = 1, \ell_2 = 0$):
$$D^{(1)} \otimes D^{(0)} = D^{(1)}$$
Output type: just 1. A vector times a scalar is a vector. Makes sense!

**A vector and a quadrupole** ($\ell_1 = 1, \ell_2 = 2$):
$$D^{(1)} \otimes D^{(2)} = D^{(1)} \oplus D^{(2)} \oplus D^{(3)}$$
Output types: 1, 2, 3. Dimensions: 3 + 5 + 7 = 15 = 3 × 5. Check!

### The "Triangle Rule" (from Quantum Mechanics)

If you've studied quantum mechanics, this is **angular momentum addition**:

> When you combine a system with angular momentum $\ell_1$ and another with angular momentum $\ell_2$, the total angular momentum can be $\ell = |\ell_1 - \ell_2|, |\ell_1 - \ell_2| + 1, \ldots, \ell_1 + \ell_2$.

This is called the **triangle rule** because $\ell_1, \ell_2, \ell$ must satisfy the triangle inequality.

---

## 5.3 The Clebsch-Gordan Coefficients: The Actual Numbers

The CG decomposition tells us WHICH types appear in the product. The **Clebsch-Gordan coefficients** $C^{\ell_1 m_1, \ell_2 m_2}_{\ell m}$ tell us HOW to compute each output component from the input components.

The formula for the type-$\ell$ output:

$$(\mathbf{f}^{\ell_1} \otimes_{CG} \mathbf{f}^{\ell_2})^\ell_m = \sum_{m_1=-\ell_1}^{\ell_1} \sum_{m_2=-\ell_2}^{\ell_2} C^{\ell_1 m_1, \ell_2 m_2}_{\ell m} \, f^{\ell_1}_{m_1} \, f^{\ell_2}_{m_2}$$

**What this says**: To get the $m$-th component of the type-$\ell$ output, take specific weighted sums of products of input components. The weights are the CG coefficients — these are FIXED numbers from mathematics, NOT learned.

### The Vector × Vector Example, Spelled Out

For $\ell_1 = \ell_2 = 1$, the outputs are:

**Type-0 output** ($\ell = 0$, scalar, 1 component):
$$(\mathbf{a} \otimes_{CG} \mathbf{b})^0_0 = \frac{1}{\sqrt{3}}(a_x b_x + a_y b_y + a_z b_z) = \frac{1}{\sqrt{3}} \mathbf{a} \cdot \mathbf{b}$$

This is (up to normalization) the dot product! The CG coefficients for this case are $\frac{1}{\sqrt{3}}$ for each matching component.

**Type-1 output** ($\ell = 1$, vector, 3 components):
$$(\mathbf{a} \otimes_{CG} \mathbf{b})^1 \propto \mathbf{a} \times \mathbf{b}$$

This is (up to normalization) the cross product!

**Type-2 output** ($\ell = 2$, quadrupole, 5 components):
The symmetric traceless part of the outer product.

---

## 5.4 Why CG Products Are the ONLY Way

Here's the deep mathematical reason why CG products matter:

> **Theorem (Schur's lemma for bilinear maps)**: Any bilinear map $B: V_{\ell_1} \times V_{\ell_2} \to V_\ell$ that is equivariant (commutes with rotations) must be proportional to the CG projection onto the $\ell$-component.

In plain English: **the CG tensor product is the ONLY way to multiply two steerable features and get another steerable feature while maintaining equivariance.**

There is no other option. You can scale it (multiply by a learned weight), but the structure is fixed by the mathematics. This is both a constraint and a feature:
- **Constraint**: You can't invent a new way to multiply geometric features
- **Feature**: Any equivariant product you need is guaranteed to be a CG product — you don't have to search for the right formula

---

## 5.5 Learnable Tensor Products: Where Learning Happens

In the CG product, the CG coefficients are FIXED. So where does the learning happen?

Answer: **path weights**. We introduce learnable scalars $w_{\ell_1, \ell_2, \ell}$ that scale each output path:

$$(\mathbf{u} \otimes_w \mathbf{v})^\ell_m = \sum_{\ell_1, \ell_2} w_{\ell_1, \ell_2, \ell} \sum_{m_1, m_2} C^{\ell_1 m_1, \ell_2 m_2}_{\ell m} \, u^{\ell_1}_{m_1} \, v^{\ell_2}_{m_2}$$

**The key insight**: The CG coefficients (the geometry) are fixed. The path weights (the learning) are scalar. This separation is beautiful — the network learns WHAT to compute (via weights) but the HOW is dictated by geometry (via CG coefficients). Equivariance is guaranteed regardless of what the weights are!

### Analogy: A Recipe

- **CG coefficients** = the recipe (how to combine ingredients). Fixed by nature.
- **Path weights** = how much of each dish to serve. Learned by the network.

You always make the dot product, cross product, and traceless tensor the same way. But the network learns how much importance to give each one.

---

## 5.6 Computational Cost: Why This Is Expensive

The CG tensor product is the computational bottleneck of equivariant networks.

**Naive cost**: For features with maximum degree $L$ and $C$ channels per type:
- There are $O(L)$ types in each input
- Each type has up to $O(L)$ components
- Each coupling involves a sum over $O(L)$ terms
- Total: $O(C^2 L^3)$ per pair of features — compared to $O(C^2)$ for a standard linear layer

**At $L_{\max} = 2$**: The overhead is manageable — roughly $2\text{--}3\times$ compared to standard.

**At $L_{\max} = 3$ or higher**: Gets expensive fast. This is why the roadmap recommends starting with $L_{\max} = 1$ (scalar + vector only).

### Optimization Strategies

1. **Sparse paths**: Don't compute ALL possible CG couplings. Skip paths that contribute little (e.g., $2 \otimes 2 \to 4$).
2. **Use libraries**: `e3nn` has optimized CUDA kernels.
3. **eSCN trick**: Reduce SO(3) operations to SO(2) operations (much cheaper).

---

## 5.7 A Complete Small Example

Let's trace through a concrete CG product step by step.

**Input features:**
- $\mathbf{u}$: 1 scalar ($u_0 = 3.0$) + 1 vector ($\mathbf{u}_1 = (1, 0, 2)$)
- $\mathbf{v}$: 1 scalar ($v_0 = 2.0$) + 1 vector ($\mathbf{v}_1 = (0, 1, -1)$)

**Possible CG paths:**

| Input types | Output type | What it computes |
|-------------|------------|-----------------|
| $0 \otimes 0 \to 0$ | scalar | $u_0 \cdot v_0 = 6.0$ |
| $0 \otimes 1 \to 1$ | vector | $u_0 \cdot \mathbf{v}_1 = (0, 2, -2)$ (scalar times vector) |
| $1 \otimes 0 \to 1$ | vector | $\mathbf{u}_1 \cdot v_0 = (2, 0, 4)$ (vector times scalar) |
| $1 \otimes 1 \to 0$ | scalar | $\mathbf{u}_1 \cdot \mathbf{v}_1 = -2$ (dot product) |
| $1 \otimes 1 \to 1$ | vector | $\mathbf{u}_1 \times \mathbf{v}_1 = (-2, 1, 1)$ (cross product) |
| $1 \otimes 1 \to 2$ | quadrupole | (symmetric traceless, 5 components) |

With learnable weights $w_{path}$, the network outputs:

$$\text{scalar output} = w_1 \cdot 6.0 + w_2 \cdot (-2)$$
$$\text{vector output} = w_3 \cdot (0,2,-2) + w_4 \cdot (2,0,4) + w_5 \cdot (-2,1,1)$$
$$\text{quadrupole output} = w_6 \cdot (\text{5 components})$$

Each of these outputs transforms correctly under rotation, no matter what the weights are!

---

## 5.8 CG Products in Equivariant Attention

In the equivariant transformer (Phase 2 of the roadmap), CG products appear in two places:

1. **Computing invariant attention weights**: The type-0 (scalar) component of $\mathbf{q} \otimes_{CG} \mathbf{k}$ gives rotation-invariant scores. The dot product of two type-1 vectors is invariant — perfect for attention scores that shouldn't change when you rotate the scene.

2. **Value aggregation (optional)**: Instead of just weighted-averaging values (which preserves types but doesn't mix them), we can use CG products to create richer interactions — converting, say, pairs of vectors into quadrupoles.

---

## 5.9 Summary

| Concept | What It Is | Analogy |
|---------|------------|---------|
| Tensor product $D^{(\ell_1)} \otimes D^{(\ell_2)}$ | Combining two types | Multiplying polynomials (degrees add) |
| CG decomposition | Splitting the product into irreps | Factoring the result |
| CG coefficients $C^{\ell_1 m_1, \ell_2 m_2}_{\ell m}$ | The fixed coupling numbers | Recipe steps |
| Path weights $w_{\ell_1, \ell_2, \ell}$ | Learnable scales per output path | How much of each dish to serve |
| $1 \otimes 1 \to 0$ | Dot product (scalar from two vectors) | Measuring alignment |
| $1 \otimes 1 \to 1$ | Cross product (vector from two vectors) | Measuring perpendicularity |
| $1 \otimes 1 \to 2$ | Traceless symmetric tensor | Measuring shape/anisotropy |

**Key takeaway**: The CG tensor product is the mathematical engine of equivariant neural networks. It's the ONLY equivariant way to multiply features. The geometry is fixed; the learning is in the scalar path weights.

**Next**: How do we put all of this together into an equivariant neural network?
