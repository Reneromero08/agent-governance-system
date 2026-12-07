---
id: "ADR-046"
title: "Governance, ADR, Canon, and Tooling Deslopification"
status: "Accepted"
date: "2026-12-06"
review_date: null
confidence: "High"
impact: "High"
tags: ["governance", "adr", "canon", "cleanup", "hardening"]
---

# ADR-046: Governance, ADR, Canon, and Tooling Deslopification

**Supersedes:** ADR-005, ADR-014, ADR-019, ADR-025, ADR-027, ADR-030, ADR-033, ADR-035 (and records archival of ADR-002, ADR-013, ADR-031; renumbers `decisions/ADR-036` to ADR-045)
**Updates:** ADR-000, ADR-001, ADR-004, ADR-006, ADR-007, ADR-008, ADR-010, ADR-011, ADR-012, ADR-015, ADR-016, ADR-017, ADR-018, ADR-020, ADR-021, ADR-023, ADR-024, ADR-026, ADR-028, ADR-029, ADR-032, ADR-034, ADR-037, ADR-038, ADR-039, ADR-040, ADR-041, ADR-042, ADR-043, ADR-044, ADR-∞

## Context

A line-by-line forensic audit of 176 governance files across `LAW/CONTEXT/`, `LAW/CANON/`, `LAW/SCHEMAS/`, `AGENTS.md`, `NAVIGATION/maps/`, `CAPABILITY/SKILLS/governance/`, and `CAPABILITY/TOOLS/` surfaced severe drift and broken enforcement:

1. **ADR ID collision and stale history:** `LAW/CONTEXT/decisions/ADR-036-runs-directory-hygiene.md` collided with immutable `LAW/CONTEXT/archive/ADR-036-exclude-memory-archive-from-packer.md` (sealed in `v3.9.0`), retired subsystem ADRs still sat in `decisions/` with `status: Accepted`, and pre-6-bucket paths (`CANON/`, `TOOLS/`, `SKILLS/`, `CONTEXT/`) remained across early ADRs.
2. **Canon contradictions and unregistered squatters:** Seven cross-file contradictions existed across `LAW/CANON/` (4 authority gradients, 4 implementation-report paths, 7 canon versions, ML deps mandated in `AGENTS.md` while banned in `critic.py`), and 15 of 16 files under `LAW/CANON/SEMANTIC/` + `DISTRIBUTED_PROOF_OF_THOUGHT.md` were unregistered in `canon.json` and violated `INV-009` (max 300 lines) despite backing real Cortex/SPC/ELO/Swarm specifications.
3. **Silent-pass and broken governance tools/skills:** `ci-trigger-policy` silently passed due to PyYAML 1.1 parsing `on:` as boolean `True`; `adr-create`, `emergency.py`, `canonical-doc-enforcer`, and `LAW/SCHEMAS/jobspec.schema.json` had runtime crashes; `CAPABILITY/PRIMITIVES/preflight.py` CLI returned mocked `"0"*64` hashes; `check-canon-governance.js` was the sole remaining Node.js dependency in pre-commit/CI/MCP; and 39 files were proven line-by-line zero-salvage dead code, stubs, or obsolete duplicates.

## Decision

Execute a 5-wave, zero-content-loss governance refactor with explicit user approval (`ADR-010`, `ADR-016`, `INV-010`):

1. **ADRs (`LAW/CONTEXT/`):**
   - Renumber `decisions/ADR-036-runs-directory-hygiene.md` to `ADR-045-runs-directory-hygiene.md`; preserve original `archive/ADR-036` as `Superseded` by `ADR-041`.
   - Archive 11 dead/superseded/rejected ADRs (`002, 005, 013, 014, 019, 025, 027, 030, 031, 033, 035`) to `LAW/CONTEXT/archive/` with accurate statuses (`Superseded`/`Deprecated`/`Rejected`); fix statuses on `archive/{003, 022, 036}`.
   - Keep `ADR-028` (sole SCL/SPC/GOV-IR ADR) and `ADR-042`/`043`/`044` separate; deslopify active ADRs (paths, hashes, critical drift in `ADR-040`, `ADR-034`, `ADR-032`, `ADR-004`, `ADR-006`, `ADR-024`, `ADR-029`, `ADR-∞`) and `LAW/CONTEXT/README.md`.
2. **Canon (`LAW/CANON/`) & MCP Sync:**
   - Keep `LAW/CANON/SEMANTIC/TOKEN_RECEIPT_SPEC.md` active; relocate the 13 unregistered Cortex/SPC/GOV-IR/ELO/Cassette specs (merging 8 `CODEBOOK_SYNC_*` chapters into 1 with zero content loss) and `DISTRIBUTED_PROOF_OF_THOUGHT.md` to `NAVIGATION/CORTEX/docs/`; delete machine-generated `TOKENIZER_ATLAS.json` (`INV-006`).
   - Extract unique load-bearing rules from `THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md` (Art. V), `ARBITRATION.md` (tie-breakers), `DEPRECATION.md` + `MIGRATION.md` (into `VERSIONING.md` v3.1.0), `SYSTEM_BUCKETS.md` (into `INV-001`), and `IMPLEMENTATION_REPORTS.md` (into `DOCUMENT_POLICY.md`), then archive the 13 retired/consolidated Canon files into `LAW/CANON/archive/` per `INV-010`.
   - Reconcile all surviving Canon docs (`AGREEMENT.md` unambiguously #1), sync `LAW/CANON/canon.json` (`version: "3.1.0"`), and update `CAPABILITY/MCP/{server.py,schemas/tools.json,schemas/resources.json,MCP_SPEC.md,README.md}` in lockstep.
3. **Root Docs, Maps & Style Preferences:**
   - Fold all unique rules from `STYLE-{001,003,004,005}` (including `git add .`/`-A` ban, no direct push to `main`, and `ALLOW_PUSH.token` receipt path) into slimmed `AGENTS.md` and `CONTRACT.md`, then archive those 4 styles (retaining fixed `STYLE-000` and `STYLE-002`).
   - Slim `AGS_ROADMAP_V4.md`; update `SYSTEM_MAP.md` (6 buckets, real MCP flow) & `ENTRYPOINTS.md`; remove `DATA_FLOW.md`, `CATALYTIC_DOMAINS.md`, and `FILE_OWNERSHIP.md` after migrating real facts.
4. **Governance Skills & Schemas:**
   - Salvage and fix `canonical-doc-enforcer` (unifying `CONTENT_HASH` body-only convention with `hash_inbox_file.py`), `adr-create`, `invariant-freeze`, `master-override`, `critic-run`, and `intent-guard`.
   - Extract `commit-ceremony` into `commit-manager` (`operation: "ceremony"`) and retire `commit-ceremony/`.
   - Migrate `LAW/SCHEMAS/examples/swarm.example.json` to `LAW/CONTRACTS/fixtures/catalytic/phase0/valid/swarm_ok.json`, wire `swarm.schema.json` into `SwarmRuntime` & `test_schemas.py`, fix `jobspec.schema.json` external `$ref`, update `VERSIONING_POLICY.md` & `LAW/SCHEMAS/README.md`, and delete 5 zero-salvage governance skills + 8 orphaned schemas/examples.
5. **Governance Tools, Linters, ELO/TokenReceipt Salvage & Hardening:**
   - Port `CAPABILITY/TOOLS/check-canon-governance.js` into `CAPABILITY/TOOLS/governance/critic.py` (eliminating Node.js from pre-commit, CI, and MCP `governance_check`).
   - Extract real git/canon preflight checks from `governance/preflight.py` into `CAPABILITY/PRIMITIVES/preflight.py`, prompt-canon hash verification from `verify_canon_hashes.py` and AST terminal-spawning checks from `terminal_hunter.py` into `critic.py`, and prompt lint checks E/F/G from `lint_prompt_pack.sh` into `prompt-runner/run.py`.
   - Salvage and fix `emergency.py` (including `.quarantine` restore deadlock), `cleanup.py`, `elo_{db,engine,dashboard}`, `search_logger.py`, and `token_receipt.py`; organize SPC/SCL tooling under `CAPABILITY/TOOLS/spc/` and move `model_router.py` alongside `swarm_runtime.py` in `CAPABILITY/PIPELINES/model_router.py` (preserving `ADR-040` `THOUGHT/LAB/` boundary separation); delete 24 proven zero-salvage tools/linters/primitives.
   - Refine `critic.py` (`ADR-016` ceremony check recognizes authorized refactors accompanied by a new ADR + `CHANGELOG.md`, enforces global ADR ID uniqueness across `decisions/` + `archive/`, enforces `FormatChecker()` in `schema_validator.py`).

## Alternatives considered

- **Bulk delete all unreferenced specs and tools:** Rejected after line-by-line forensic inspection proved 15 Semantic/DPT specs, `canonical-doc-enforcer`, `emergency.py`, `cleanup.py`, ELO core, and `token_receipt.py` contain active/roadmap-backed engineering.
- **Leave retired subsystems in place to avoid churn:** Rejected because broken gates (`ci-trigger-policy`, mocked `preflight.py`, `ADR-036` collision, 7 Canon contradictions) actively degrade agent reliability and CI integrity.

## Rationale

Separating active daily governance (`LAW/CANON/`, `CAPABILITY/TOOLS/governance/critic.py`) from living subsystem protocol docs (`NAVIGATION/CORTEX/docs/`), experimental research (`THOUGHT/LAB/`), and immutable history (`LAW/CANON/archive/`, `LAW/CONTEXT/archive/`) eliminates contradictions and silent-pass theater without destroying a single byte of real engineering or specification work.

## Consequences

- Active `LAW/CANON/` shrinks from 46 to 18 crisp, non-contradictory files registered 1:1 in `canon.json` and MCP `tools.json`.
- Node.js is no longer required for pre-commit hooks, GitHub `Contracts` CI, or MCP `governance_check`.
- `critic.py` mechanically blocks ADR ID collisions, invalid dates, prompt-canon hash drift, visible terminal spawning, and unauthorized `LAW/CONTEXT/` edits.
- All 5 waves are verified by `critic.py`, `verify_governance.py`, `ags_mcp_entrypoint.py --test`, `LAW/CONTRACTS/runner.py`, and `push_test_plan.py --force-all-risk-groups`.

## Enforcement

- `CAPABILITY/TOOLS/governance/critic.py` (canon governance, schema validation with `FormatChecker`, global ADR uniqueness, prompt-canon hashes, AST terminal spawning, `ADR-016` ceremony check).
- `CAPABILITY/MCP/verify_governance.py` and `CAPABILITY/TESTBENCH/01_core/{test_critic,test_canon_governance_check,test_mcp_server_governance}.py`.

## Review triggers

- When Phase 2 Swarm (`NAVIGATION/CORTEX/docs/DISTRIBUTED_PROOF_OF_THOUGHT.md`) or SPC/GOV-IR (`NAVIGATION/CORTEX/docs/`) graduates to production Canon via ADR.
- If a future governance change requires relaxing or extending `ADR-016` ceremony rules.
