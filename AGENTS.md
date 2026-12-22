# AGENTS.md

Standing instructions for every coding agent working in this repository (Claude Code, Copilot, Codex, …). `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

manipy: manifold alignment, dimensionality reduction and hyperspectral (HSI)
workflows in JAX. It sits on top of
[kernellib](https://github.com/jejjohnson/kernellib) (graphs, Laplacians,
eigenmaps, kernel PCA, kernel methods) and
[gaussx](https://github.com/jejjohnson/gaussx) (structured operators, solvers,
`eigh_generalized`, `SparseOperator`). It owns manifold alignment,
non-spectral-graph embeddings (Isomap, the LLE family, diffusion maps),
out-of-sample extension, HSI workflows, embedding-quality and classification
metrics, dataset loaders, and scikit-learn adapters. Built with Python 3.12+,
uv, pytest, mystmd, and Zensical.

The PyPI distribution is **`manipy-jax`** (`manipy` is taken by an unrelated
project); the import package is `manipy`.

The plan lives in kernellib's published roadmap, `docs/roadmap/roadmap-manipy.md`
(<https://github.com/jejjohnson/kernellib/blob/main/docs/roadmap/roadmap-manipy.md>):
scope, package layout, the manifold alignment specification, and the phases
M0 to M5. Read it before adding a module. Work is tracked as GitHub issues.

The 2018 `manilearn/` code is preserved on the `legacy` branch and the
`v0.0.0-legacy` tag. It is a feature list and a numerical reference, never
code to copy: several of its modules never ran.

### Boundaries

- **manipy imports kernellib and gaussx; they never import manipy.** Anything that is a graph, a Laplacian, a graph kernel, Laplacian / Schrödinger eigenmaps, LPP / SEP or kernel PCA lives in kernellib. manipy **uses** it and never re-exports it: users import `kernellib.LaplacianEigenmaps` directly, and the docs say so. If a needed primitive is missing, add it to kernellib or gaussx, not here.
- **manipy never imports `numpyro` or pyrox.** `import manipy` must load neither (`tests/test_imports.py` enforces it).
- **The core never imports scikit-learn.** scikit-learn appears only in the adapter subpackage `manipy.sklearn` (extra `manipy-jax[sklearn]`), which wraps core objects in scikit-learn's estimator API and is never imported from the core. `import manipy` must not load `sklearn`.
- Optional extras (`neighbors`, `data`) are imported inside the function that needs them, only when chosen. `pooch`, `scipy.io` and pynndescent never load on `import manipy`.
- **kernellib and gaussx are pinned by git tag** in `[tool.uv.sources]` until they are on PyPI, with a matching `>=` floor in `dependencies`. gaussx is declared as the one split package manipy imports from, `gaussx-linalg`, at the tag `gaussx-v0.10.0` that kernellib's own pin also names, so no override is needed. Bump the kernellib tag and the gaussx tag together.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Package structure, Coding conventions |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | Test tiers, Tests that assert on random draws, Array operations |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation, Notebooks |

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier (no coverage)
uv run poe test-docs        # the tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-all         # every tier
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/manipy scripts
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-serve       # build, then serve public/ at :8000
```

Run part of the suite with plain pytest:

```bash
uv run pytest tests/test_public_api.py::test_all_is_sorted_and_unique -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures. Run the slow and integration tests of what you touched too.
2. `uv run --group lint ruff check .`: the entire repo. Never lint a subdirectory: that misses errors in `tests/` and `scripts/` that CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck`.
5. After changing docs or docstrings: `uv run poe docs`.
6. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject; CI checks PR titles. Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- release-please cuts the releases and bumps the version; don't bump it by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing one first, and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- A comment of the Copilot or Codex reviewer is also hidden once its thread is resolved (the `hide-bot-comments` skill); a person's comment never is.

## Plans

Plans go in `.plans/` (gitignored, never committed); track work in GitHub issues. The published roadmap lives in kernellib's `docs/roadmap/`; manipy's `docs/roadmap/` only points at it.
