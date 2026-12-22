---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Package structure

All implementation lives in `src/manipy/`. The public API is flat and re-exported through `src/manipy/__init__.py`; `__all__` there is the contract, and `tests/test_public_api.py` enforces it. A new top-level module is added to `SUBMODULES` in that test and given an API doc page. Subpackages are private (`_name`) except `sklearn`.

The planned layout (roadmap §3). Directories and files are created by the phase that needs them, so some below do not exist yet:

| Path | Contents | Phase |
|---|---|---|
| `__init__.py` | Flat public API; `__all__` is the contract | M0 |
| `_alignment/` | `_domains.py` (`Domain` container, joint block assembly), `_class_graphs.py` (same / different-label quadratic forms, SSMA rescaling), `_linear.py` (`ManifoldAlignment`: `"wang"`, `"ssma"`, `"sema"`), `_kernel.py` (`KernelManifoldAlignment`, KEMA) | M1, M4 |
| `_embeddings/` | `_isomap.py` (Isomap, landmark Isomap), `_lle.py` (LLE, modified LLE, Hessian LLE, LTSA), `_diffusion_maps.py` (anisotropic α), `_tsne.py` | M3, M4 |
| `_out_of_sample.py` | Nyström extension for LE / SE / diffusion maps | M3 |
| `_hsi/` | `_image.py` (`image_to_array` / `array_to_image`, `pixel_coordinates`, `pixel_graph`), `_potentials.py` (image-level Schrödinger potentials on top of kernellib), `_splits.py` (`stratified_split`) | M2 |
| `_metrics/` | `_quality.py` (trustworthiness, continuity, LCMC, `knn_preservation`), `_classification.py` (overall / average / per-class accuracy, Cohen's kappa) | M2 |
| `_datasets/` | `_synthetic.py` (`swiss_roll`, `s_curve`, `severed_sphere`; JAX, keyed), `_hsi.py` (Indian Pines, Pavia University, Salinas; pooch download with checksums) | M2 |
| `sklearn/` | scikit-learn adapters, extra `manipy-jax[sklearn]` | with each estimator |

Dependency direction is one-way: foundations (`_datasets`, `_metrics`, `_hsi`) → methods (`_alignment`, `_embeddings`, `_out_of_sample`) → adapters (`sklearn`). Nothing in a lower layer imports a higher one.

## Coding conventions

- Estimators are `equinox.Module` subclasses (immutable, PyTree-compatible): configuration in the constructor, `fit` returns the fitted module, and fitted fields are `None` before `fit`. Helpers are pure functions.
- Use `jaxtyping` annotations for array shapes
- Use `einx` for **every operation on a dense array** (anything that is not a lineax operator), in `src/` and `tests/`:
  - contractions and transposes: `einx.dot("j i, j -> i", A, x)`, never `A.T @ x`, `jnp.einsum` or `jnp.transpose`;
  - reshapes: `einx.rearrange`, never `.reshape` or `jnp.reshape`;
  - axis reductions: `einx.mean("i [j] -> i", K)`, never `jnp.mean(K, axis=0)` (likewise `sum`, `max`, `std`, ...);
  - broadcasting against inserted axes: `einx.subtract("i j, j -> i j", K, col)`, never `K - col[None, :]` (likewise `einx.add`, `einx.multiply`, ...).

  Fine as they are: matvecs with no transpose (`L @ z`), full reductions (`jnp.sum(A)`), `jnp.eye` / `jnp.diag`, `jnp.concatenate` / `jnp.stack`, and lineax operator methods. Before committing, grep the diff for `axis=`, `[:, None]`, `[None, :]`, `.T` and `reshape`.
- Google-style docstrings with executable `Examples:` blocks
- Type hints on all public functions and methods
- `--doctest-modules` is in `addopts` and `src/manipy` is a `testpath`, so every `Examples:` block runs: when you change behaviour, update the examples, and check the expected output against what the code prints.
