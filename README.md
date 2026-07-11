# SE(3)-Equivariant Transformers

SO(3)-equivariant neural-network primitives in **pure PyTorch** — the geometric
building blocks toward an SE(3)-equivariant transformer for multi-view 3D
reconstruction.

Most equivariant-network code depends on `e3nn`. This project implements the core
representation-theory machinery from scratch, to keep the geometry explicit,
readable, and dependency-light.

## Why equivariance?

A function is *equivariant* to a group $G$ if it commutes with the group's action:
transforming the input by $g \in G$ transforms the output the same way. For 3D
data, baking SE(3) (rotation + translation) equivariance into the architecture
gives geometric consistency and better sample efficiency by construction, rather
than forcing the network to learn it from data augmentation.

## Implemented primitives

| Module | What it does |
|---|---|
| `spherical_harmonics.py` | Real spherical-harmonic basis functions |
| `wigner_d.py` | Wigner-D matrices for SO(3) representations |
| `cg_coefficients.py` | Clebsch–Gordan coefficients |
| `cg_tensor_product.py` | Equivariant tensor products of irreps |
| `equivariant_linear.py` | SE(3)-equivariant linear layers |
| `gated_nonlinearity.py` | Gated nonlinearities for equivariant features |
| `utils.py` | Supporting utilities |

## Status

- **Done:** the equivariant primitives library above (Phase 1).
- **Planned:** SE(3)-equivariant attention, integration with a frozen DINOv2
  backbone, Lie-group loss functions, and training/evaluation for multi-view 3D
  reconstruction.

See [`roadmap_se3_equivariant_transformers.md`](roadmap_se3_equivariant_transformers.md)
for the full research plan and design.

## Install

```bash
git clone https://github.com/dantelok/se3-equivariant-transformers.git
cd se3-equivariant-transformers
pip install -e .          # add [test] for the test extras
```

Requires `torch>=2.0` and `numpy>=1.24`.

## Usage

```python
# TODO: replace with the actual public API (class/function names)
from se3_transformer import spherical_harmonics, wigner_d, equivariant_linear
# ... minimal example computing SH features / applying an equivariant layer
```

> The tests under `tests/` are the most accurate reference for the current API.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

TODO: add a license (MIT is a common choice for research code).
