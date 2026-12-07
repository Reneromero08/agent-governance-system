# Glossary

This glossary defines canonical terms used throughout the Agent Governance System (`INV-002` stable token grammar).

- **Canon** — The authoritative governance files under `LAW/CANON/` defining the law and invariants of the system.
- **Context** — Records in `LAW/CONTEXT/` (`decisions/`, `preferences/`, `archive/`) capturing rationale and decision history.
- **Map** — Documents in `NAVIGATION/maps/` describing repository layout and entrypoints for changes.
- **Skill** — A modular, versioned capability under `CAPABILITY/SKILLS/` with `SKILL.md`, `run.py`, `validate.py` (or `_TEMPLATE/validate.py`), and `fixtures/`.
- **Contract** — A rule or constraint encoded as fixtures and schemas in `LAW/CONTRACTS/` and `LAW/SCHEMAS/`, enforced by `runner.py` and `critic.py`.
- **Fixture** — A concrete deterministic test case (`input.json` + `expected.json`) gating changes (`INV-004`).
- **Runner** — `LAW/CONTRACTS/runner.py`, which executes all skill fixtures and reports pass/fail status.
- **Cortex** — The repository knowledge and query layer (`NAVIGATION/CORTEX/`, `resident.db`, and pure-stdlib MCP `cortex_query` in `CAPABILITY/MCP/server.py`).
- **Memory** — Persistent historical archives (`MEMORY/ARCHIVE/`) and cross-session memory (`NAVIGATION/CORTEX/cassettes/resident.db`).
- **Token grammar** — The canonical vocabulary and symbolic definitions that decouple intent from implementation (`INV-002`).
- **BUILD** — Reserved for disposable user build outputs; system tooling must never write here (`INV-006`).
- **ADR** — Architecture Decision Record under `LAW/CONTEXT/decisions/` capturing context, decision, rationale, and enforcement.
- **Manifest** — A machine-readable inventory listing files and SHA-256 hashes (e.g., `OUTPUT_HASHES.json`, `RELEASE_MANIFEST.json`) for integrity verification.
- **Critic** — `CAPABILITY/TOOLS/governance/critic.py`, the pre-commit and CI governance gate enforcing schemas, canon changelog, ADR uniqueness, anti-theater hygiene, and safety invariants.
- **Authority gradient** — The precedence hierarchy resolving conflicts between sources, defined in `LAW/CANON/CONSTITUTION/CONTRACT.md`.
- **Invariant** — A locked architectural constraint listed in `LAW/CANON/CONSTITUTION/INVARIANTS.md`.
- **Change ceremony** — Required steps for governance changes: ADR, canon/code update, fixtures/tests, version update, and `CHANGELOG.md`.
- **Entity** — A structured governance or memory record with stable ID, type, title, tags, and path.
- **Query** — A governed read operation via `CAPABILITY/MCP/server.py` (`canon_read`, `context_search`, `cortex_query`) rather than ad-hoc raw scraping.
- **MASTER_OVERRIDE** — A per-prompt Sovereign directive token authorizing bypass of repository governance rules with mandatory logging to `LAW/CONTRACTS/_runs/override_logs/master_override.jsonl` (`ADR-011`).
