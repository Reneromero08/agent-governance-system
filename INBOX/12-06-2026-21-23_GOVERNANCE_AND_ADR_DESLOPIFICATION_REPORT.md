---
uuid: 8d5f4c12-9a3b-4e71-b2c4-7f1a6e9c3046
title: "Forensic Governance, ADR, Canon, Skill & Tooling Deslopification Report"
section: report
bucket: reports
author: Antigravity
priority: High
created: 2026-12-06 21:23
modified: 2026-12-06 21:23
status: Complete
summary: "5-wave forensic governance refactor governed by ADR-046 (Canon v3.1.0): 232 tracked files changed (+2,243 / -25,271 lines), 47/47 schema-valid unique ADRs, 18 active Canon docs synced with MCP, zero Node.js in governance CI, 100% salvaged live tooling, and 494/494 passing tests."
tags:
- governance
- adr-046
- canon
- deslopification
- refactoring
---
<!-- CONTENT_HASH: 06a4a83b5208199716f8e555aa93c43ee503e22faf78a458451aabe6c76c7feb -->

<!-- CONTENT_HASH: pending -->

# Forensic Governance, ADR, Canon, Skill & Tooling Deslopification Report

## 1. Executive Summary

Following a line-by-line forensic salvageability audit across all ADRs (`LAW/CONTEXT/`), Canon (`LAW/CANON/`), root governance docs (`AGENTS.md`, `AGS_ROADMAP_V4.md`), maps (`NAVIGATION/maps/`), governance skills (`CAPABILITY/SKILLS/governance/`), schemas (`LAW/SCHEMAS/`, `LAW/CONTRACTS/`), and governance tools/linters/primitives (`CAPABILITY/TOOLS/`, `CAPABILITY/PRIMITIVES/`), we executed a 5-wave refactor governed by `ADR-046` and Canon `v3.1.0`.

- **Net repository footprint change:** `232` tracked files modified/deleted (`+2,243` insertions / `-25,271` deletions) plus `28` new/archived/relocated paths (`282` staged entries total).
- **Zero salvageable value lost:** Every file slated for archival, relocation, or deletion was traced line-by-line against active code, CI, and `AGS_ROADMAP_V4.md`. Load-bearing rules, roadmap-backed subsystems (`canonical-doc-enforcer`, `elo_{db,engine}`, `token_receipt.py`, `emergency.py`, `swarm.schema.json`, `SPC`/`GOV-IR`/`DPT` specs), and sole historical schemas (`ADR-031` SQLite+FTS5+vector DDL) were salvaged, repaired, or relocated intact.
- **Zero Node.js left in governance CI:** `check-canon-governance.js` was ported cleanly to Python inside `CAPABILITY/TOOLS/governance/critic.py` (`--canon-governance-only`), wired into `.githooks/pre-commit`, `.github/workflows/contracts.yml`, and MCP `governance_check`.

---

## 2. Wave-by-Wave Changes

### Wave 1 — ADRs & `LAW/CONTEXT/`
- Authored `LAW/CONTEXT/decisions/ADR-046-governance-deslopification.md` to govern the refactor under `ADR-016`.
- Resolved the `ADR-036` ID collision by renumbering `LAW/CONTEXT/decisions/ADR-036-runs-directory-hygiene.md` → `LAW/CONTEXT/decisions/ADR-045-runs-directory-hygiene.md` (fixing `.gitignore` documentation and removing a dead `INBOX/roadmaps/` reference).
- Archived 11 superseded/deprecated/rejected ADRs from `decisions/` to `LAW/CONTEXT/archive/` with accurate statuses and archival notes: `ADR-002`, `ADR-005`, `ADR-013`, `ADR-014`, `ADR-019`, `ADR-025`, `ADR-027`, `ADR-030`, `ADR-031` (preserving the sole 4-table SQLite+FTS5+vector DDL), `ADR-033`, and `ADR-035`.
- Corrected statuses on the 3 previously archived ADRs (`archive/{ADR-003,ADR-022,ADR-036}`) from `Accepted` → `Superseded`.
- Preserved `ADR-028` (sole active SCL/SPC/GOV-IR ADR, repointed to new spec paths) and kept `ADR-042`, `ADR-043`, and `ADR-044` separate.
- Deslopified remaining active ADRs (`000, 001, 004, 006, 007, 008, 010, 011, 012, 015, 016, 017, 018, 020, 021, 023, 024, 026, 028, 029, 032, 034, 037, 038, 039, 040, 041, 042, 043, ADR-∞`), recomputed `CONTENT_HASH`es, and updated `LAW/CONTEXT/README.md`.
- Verified **47/47 unique ADRs** (`33` active in `decisions/` + `14` in `archive/`) pass `adr.schema.json` with `FormatChecker()` and zero duplicate IDs.

### Wave 2 — `LAW/CANON/` Reclassification, Rule Extraction & MCP Sync
- Relocated 5 Cortex/SPC/GOV-IR/ELO/Cassette specs from `LAW/CANON/SEMANTIC/` → `NAVIGATION/CORTEX/docs/` (`CASSETTE_NETWORK_SPEC.md`, `CASSETTE_NETWORK_THEORY.md`, `GOV_IR_SPEC.md`, `SPC_SPEC.md` with extracted Semiotic Foundation Art. V receipted-claims appendix, and `VECTOR_ELO_SPEC.md` with contradictory legacy `0.7*sim + 0.3*elo` formula removed).
- Merged all 8 `CODEBOOK_SYNC_*.md` chapter files sequentially with zero content loss into `NAVIGATION/CORTEX/docs/CODEBOOK_SYNC_PROTOCOL_COMPLETE.md` and deleted the 8 chapter fragments.
- Relocated `LAW/CANON/CATALYTIC/DISTRIBUTED_PROOF_OF_THOUGHT.md` → `NAVIGATION/CORTEX/docs/DISTRIBUTED_PROOF_OF_THOUGHT.md` and deleted generated `LAW/CANON/SEMANTIC/TOKENIZER_ATLAS.json` (`INV-006`). Kept `LAW/CANON/SEMANTIC/TOKEN_RECEIPT_SPEC.md` active.
- Archived 13 Canon documents to `LAW/CANON/archive/` per `INV-010` (removing empty `LAW/CANON/FOUNDATION/`): `THE_SEMIOTIC_FOUNDATION_OF_TRUTH`, `FORMULA`, `INTEGRITY`, `ARBITRATION`, `DEPRECATION`, `MIGRATION`, `AGENT_SEARCH_PROTOCOL`, `IMPLEMENTATION_REPORTS`, `CODEBOOK`, `GENESIS`, `GENESIS_COMPACT`, `INDEX`, and `SYSTEM_BUCKETS`.
- Extracted every unique rule into the surviving **18 active Canon documents** (`CONTRACT.md`, `INVARIANTS.md`, `VERSIONING.md` v3.1.0, `CRISIS.md`, `STEWARDSHIP.md`, `VERIFICATION_PROTOCOL_CANON.md`, `DOCUMENT_POLICY.md`, `SECURITY.md`, `GLOSSARY.md`, `CATALYTIC_COMPUTING.md`, `CMP-01_CATALYTIC_MUTATION_PROTOCOL.md`), resolving all 7 cross-file contradictions and making `AGREEMENT.md` unambiguously authority #1.
- Updated docstring/benchmark references in `CAPABILITY/TESTBENCH/proof_spc_semantic_density_run/benchmark_cases.json` and `NAVIGATION/CORTEX/network/*.py`.
- Synced `LAW/CANON/canon.json` (`version: "3.1.0"`, `total_files: 18`) and `CAPABILITY/MCP/{server.py,selftest.py,schemas/tools.json,schemas/resources.json,MCP_SPEC.md,README.md}` (skipping `archive/` in `_resolve_canon_file`, remapping prompts `genesis` → `AGENTS.md`, `conflict_resolution` → `CONTRACT`, `deprecation_workflow` → `VERSIONING`).

### Wave 3 — `AGENTS.md`, Roadmap, Maps & Style Preferences
- Slimmed and modernized `AGENTS.md`, folding unique rules from `STYLE-{001,003,004,005}` (non-authorizing phrases `"there you go"`/`"finish it"`, default separate checkpoints, `git add .`/`-A` ban, no direct push to `main`, `ALLOW_PUSH.token` receipt path, ADR-before-code stop-gate).
- Slimmed `AGS_ROADMAP_V4.md` to `v4.6.0` (summarized completed phases, marked §3.11.4–§3.11.5 complete, fixed `release.pub` and `THOUGHT/DEPRECATED/` paths).
- Rewrote `NAVIGATION/maps/SYSTEM_MAP.md` (6-bucket layout, live MCP & CATALYTIC-DPT flows) and `NAVIGATION/maps/ENTRYPOINTS.md`; deleted 3 stale maps (`CATALYTIC_DOMAINS.md`, `DATA_FLOW.md`, `FILE_OWNERSHIP.md`).
- Archived `LAW/CONTEXT/preferences/STYLE-{001,003,004,005}.md` → `LAW/CONTEXT/archive/`; fixed `STYLE-000-template.md` to validate against `style.schema.json`; kept `STYLE-002-engineering-integrity.md` active.

### Wave 4 — Governance Skills & Schemas
- Salvaged and fixed `CAPABILITY/SKILLS/governance/canonical-doc-enforcer/run.py` (`sys.path`, cross-platform `as_posix()` exemptions, `--staged-only`, unified body-only SHA-256 hash, YAML `datetime` handling, `open_commit_gate()`, contract-runner mode) + added `validate.py` and `fixtures/basic/{input,expected}.json`.
- Unified `CAPABILITY/SKILLS/inbox/inbox-report-writer/hash_inbox_file.py` to body-only SHA-256 and refreshed `INBOX/12-04-2026-06-01_MCP_CLEANUP_AND_HARDENING_REPORT.md` so `canonical-doc-enforcer --mode validate` passes cleanly.
- Folded `commit-ceremony` into `CAPABILITY/SKILLS/commit-manager/run.py` (`op_ceremony`) + added `fixtures/ceremony/{input,expected}.json`.
- Fixed `adr-create` (`open_commit_gate()`, schema-valid frontmatter, scans `decisions/` + `archive/`, added `validate.py`), `invariant-freeze` (fail-closed exit `1`), `master-override` (isolated fixture output to `_tmp/`), `critic-run` (`open_commit_gate()`, added `validate.py`), and `intent-guard`.
- Deleted 6 retired governance skills: `canon-governance-check`, `canon-migration`, `ci-trigger-policy`, `commit-ceremony`, `repo-contract-alignment`, and `research-cache`.
- Fixed live `$ref` crash in `LAW/SCHEMAS/jobspec.schema.json` (inlined Draft-7 `token_receipt` sub-schema), migrated `swarm.example.json` → `LAW/CONTRACTS/fixtures/catalytic/phase0/valid/swarm_ok.json`, wired `swarm.schema.json` into `CAPABILITY/PIPELINES/swarm_runtime.py` and `CAPABILITY/TESTBENCH/core/test_schemas.py`, updated `LAW/SCHEMAS/{README,VERSIONING_POLICY}.md` and `LAW/CONTRACTS/README.md`, and deleted duplicate `LAW/CONTRACTS/schemas/`, `LAW/SCHEMAS/examples/`, and `LAW/SCHEMAS/manifest.schema.json`.

### Wave 5 — Tools, Linters, ELO/TokenReceipt Salvage & Gate Hardening
- Ported `CAPABILITY/TOOLS/check-canon-governance.js` into Python inside `CAPABILITY/TOOLS/governance/critic.py` (`check_canon_governance` + `--canon-governance-only`), updated `.githooks/pre-commit`, `.github/workflows/contracts.yml`, `CAPABILITY/MCP/server.py`, and `CAPABILITY/TESTBENCH/01_core/test_canon_governance_check.py`, and deleted `check-canon-governance.js`.
- Hardened `adr.schema.json` (`id`, `title` required), `schema_validator.py` (`Draft7Validator` + `FormatChecker()`, `ADR-∞` H1 regex), and `critic.py` (`check_adr_uniqueness()`, `check_prompt_canon_hashes()` + refreshed `NAVIGATION/PROMPTS/{0_ORIENTATION_CANON.md,PROMPTS_CANON_SHA256SUMS.json}`, AST `check_terminal_spawning()` for `INV-012`, `--ignore-quarantine`, and full `M`/`D`/`R*` detection in `check_context_edits()`).
- Replaced `"0"*64` mock hashes in `CAPABILITY/PRIMITIVES/preflight.py` with live git/canon/cortex/.quarantine checks (`--require-clean` opt-in).
- Ported prompt lint checks E/F/G into `CAPABILITY/SKILLS/utilities/prompt-runner/run.py` + updated `fixtures/expected.json`.
- Salvaged and repaired `emergency.py` (all 6 bugs including `.quarantine` restore deadlock via `--ignore-quarantine`), `cleanup.py`, `ags.py:789`, `review_context.py`, `provenance.py`, `token_receipt.py` (deterministic `_compute_receipt_hash()`), `token_receipt.schema.json` (removed invalid `minimum: -100` on `savings_pct`), `elo_db.py` (`get_entity()`, `ON CONFLICT`, UTC, seed paths), and `elo_engine.py` (`O(1)` K-factor, `MIN_ELO = 600.0` floor so `VERY_LOW < 800` is reachable, `.cursor` persistence in `process_search_log()`, 24h double-decay guard).
- Grouped SPC/SCL reference tools (`codebook_lookup.py`, `generate_tokenizer_atlas.py`, `scl_cli.py`, `scl_validator.py`) cleanly under `CAPABILITY/TOOLS/spc/` (fixing `PROJECT_ROOT` and sibling `sys.path` resolution) and moved `model_router.py` alongside `swarm_runtime.py` in `CAPABILITY/PIPELINES/model_router.py`, keeping the entire refactor strictly inside `MAIN` scope with zero `ADR-040` Lab boundary crossings.
- Deleted 24 proven zero-salvage tools/linters/primitives (`governance/{preflight,integrity_stack,generate_verification_receipts}.py`, `CAPABILITY/TOOLS/linters/` [11 files], `CAPABILITY/TOOLS/intent/`, `CAPABILITY/TOOLS/scl/`, `elo_ranker.py`, `prune_memory.py`, `utilities/{terminal_hunter,freeze,economy_report,tokenizer_harness,compress,lint_tokens,add_hash,rename_canon,research_cache}.py`, `PRIMITIVES/{session_auditor,token_session,token_firewall,adr_index,canon_index,skill_index,cross_ref_index}.py`).
- Added 5 regression tests in `CAPABILITY/TESTBENCH/01_core/test_critic.py` and updated root `CHANGELOG.md`.

---

## 3. Verification Matrix (Verbatim Results)

| Check | Outcome | Exit Code |
| --- | --- | --- |
| `push_test_plan.py --force-all-risk-groups --run --workers 4` | `core` (`13.59s`), `write-firewall` (`1.72s`), `mcp-capability` (`31.45s`) — **494 passed, 0 failed** (`46.76s`) | `0` |
| `CAPABILITY/PRIMITIVES/preflight.py --json` | `verdict: "PASS"`, `reasons: []`, real `canon_sha256` & `cortex_sha256` | `0` |
| `CAPABILITY/TOOLS/governance/critic.py --canon-governance-only` | `[OK] GOVERNANCE CHECK PASSED` | `0` |
| `CAPABILITY/TOOLS/governance/critic.py --verbose` | `[critic] All checks passed` | `0` |
| `CAPABILITY/MCP/verify_governance.py` | `ALL GOVERNANCE CHECKS PASSED` (8 tools, 13 resources, 18 Canon stems) | `0` |
| `LAW/CONTRACTS/ags_mcp_entrypoint.py --test` | `ALL TESTS COMPLETED` | `0` |
| `LAW/CONTRACTS/runner.py --json` | **25/25** skill fixtures passed | `0` |
| `CAPABILITY/SKILLS/governance/canonical-doc-enforcer/run.py --mode validate` | Validated cleanly | `0` |
