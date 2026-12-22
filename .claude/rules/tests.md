---
paths:
  - "tests/**"
---

# Tests

## Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- Unmarked (**unit**): offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- `@pytest.mark.docs`: reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- `@pytest.mark.slow`: correct but over 5 s (heavy numerics, `jit`+`grad`+`vmap` sweeps, convergence checks, subprocess import checks). Make it smaller first. For a parametrised test, mark only the expensive cases.
- `@pytest.mark.integration`: an end-to-end workflow, such as scikit-learn `check_estimator` sweeps, cross-library pipelines (kernellib / gaussx), dataset downloads or optional backends. Doctests under `manipy.sklearn.` are marked integration automatically by `tests/conftest.py`; slow doctests are listed in `_SLOW_DOCTESTS` there, since a doctest cannot take a decorator.
- `@pytest.mark.validation`: compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label (add it when an alignment or dimensionality-reduction method changes) | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`, a ratchet that is never lowered to make a PR pass; locally, `uv run poe test-cov` runs every tier with coverage. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

## Tests that assert on random draws

- **If the randomness is incidental** — the test checks a correctness property and any draw would do — pin the key (`jax.random.key(0)`). Deterministic makes the tolerance mean something.
- **If the test is genuinely about sampling behaviour**, bound the estimator by its own sampling distribution rather than a fixed `atol`, and say in a comment where the bound came from.

## Array operations

Tests use `einx` for dense-array operations as `src/` does: see "Coding conventions" in `.claude/rules/code.md`.
