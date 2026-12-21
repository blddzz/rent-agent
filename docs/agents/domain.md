# Domain Docs

Layout: **single-context** (root `GLOSSARY.md` + `docs/adr/`).

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root.
- **`docs/adr/`** for ADRs touching the area you are about to work in.

If `docs/adr/` does not exist yet, **proceed silently** — do not flag its absence or create it upfront. ADRs are added lazily when architectural decisions are resolved.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, refactor proposal, API/model design, or test name), use the term defined in `GLOSSARY.md` rather than synonyms listed under `_Avoid_`.

If a needed concept is missing from `GLOSSARY.md`, either align with an existing term or note the gap for glossary update.

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0001 (<title>), worth reopening because…_
