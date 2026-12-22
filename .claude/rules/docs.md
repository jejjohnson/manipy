---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

The docs are built by **two tools** and deployed as one site — see
`docs/README.md` for the full rationale.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, guides, notebooks, roadmap pointer | mystmd | `docs/*.md`, `docs/guide/`, `docs/notebooks/`, `docs/roadmap/` | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` | `/reference/` |

```bash
uv run poe docs          # build both halves, assemble into public/, verify links
uv run poe docs-api      # API reference only (fast; no Node needed)
uv run poe docs-serve    # build, then serve the assembled site at :8000
```

`scripts/build_docs.py` orchestrates this. It serves the freshly built
`site/` on port 8910 so mystmd can read the `objects.inv`, rewrites the
resulting localhost URLs to `/reference/`, repairs anchors broken by the
mystmd `$`-expansion bug, and then verifies that every internal link in the
assembled site resolves. Its pure functions are covered by
`tests/test_build_docs.py`.

**mystmd is a Node CLI**: `npm install -g mystmd`. It is not a uv dependency.

### Writing prose

Prose pages are **MyST Markdown**, not MkDocs-Material Markdown. Use
`:::{note}` / `:::{tab-set}` / `:::{dropdown}` directives, not `!!!` / `===`
/ `???` blocks.

Cross-reference the API with the `xref:` protocol and the **top-level**
exported name:

```markdown
[`ManifoldAlignment`](xref:api#manipy.ManifoldAlignment)           <!-- correct -->
[`ManifoldAlignment`](xref:api#manipy._alignment.ManifoldAlignment) <!-- avoid: see docs/README.md -->
```

A target missing from the inventory fails `myst build --strict`. Every module
gets an API page under `docs/api/` and an entry in `mkdocs.yml`'s `nav` and
in `docs/api/index.md`.

Every API page and notebook states its formulation (the maths matched to the
code), the pseudocode of the algorithm, and verified references, cited with
MyST citations from a `.bib` file under `docs/bib/` (add it to `bibliography`
in `docs/myst.yml`).

### URLs are flat

mystmd derives a page's URL from its **basename**, so `guide/architecture.md`
would be served at `/architecture/`, not `/guide/architecture/`. Keep basenames
unique across `docs/guide/`, `docs/notebooks/` and `docs/roadmap/`. Frontmatter
`slug:` is ignored. Underscores become hyphens: `notebooks/hsi_workflow.ipynb`
is served at `/hsi-workflow/`, which matters when an API page links into the
prose half with a relative URL such as `../../hsi-workflow/`.

## Notebooks

Example notebooks live in `docs/notebooks/` as executed `.ipynb` files with
their outputs committed; mystmd renders them without re-executing. Author
them in jupytext percent format, execute, then delete the `.py`. Notebooks
may use docs-group tools (matplotlib, scikit-learn); nothing under `src/`
may import them.
