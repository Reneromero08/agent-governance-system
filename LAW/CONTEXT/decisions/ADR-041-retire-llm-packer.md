---
id: "ADR-041"
title: "Retire LLM_PACKER Subsystem"
status: "Accepted"
date: "2026-12-03"
confidence: "High"
impact: "Medium"
tags: ["architecture", "governance", "memory", "retirement", "llm-packer"]
---

# ADR-041: Retire LLM_PACKER Subsystem

**Supersedes:** ADR-002 (`ADR-002-llm-packs-under-llm-packer.md`), ADR-013 (`ADR-013-llm-packer-lite-split-lite.md`)
**Updates:** ADR-001, ADR-015, INV-006 (Output roots)

## Context

`MEMORY/LLM_PACKER/` was originally created to bundle repository snapshots into Markdown packs (`MEMORY/LLM_PACKER/_packs/`) for pasting into external LLM chat interfaces. Modern chat and agent workflows connect directly to the repository or GitHub, leaving `LLM_PACKER` unused while carrying 266 MB of generated packs, a dedicated validator skill (`pack-validate`), a `cortex-toolkit` smoke operation, 10 packer-specific test modules, and output-root allowances across `LAW/CANON/`, `AGENTS.md`, primitives, and hooks.

## Decision

1. **Archive to cold storage:** Archive `MEMORY/LLM_PACKER/_packs/` (`llm_packer_packs.zip`) and the retired source/skill/test files (`llm_packer_source_and_tests_archive.zip`) to `/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/AI/Archive/AGS/2026-12-03_worktree_consolidation/`.
2. **Remove active code and skills:** Remove `MEMORY/LLM_PACKER/`, `CAPABILITY/SKILLS/utilities/pack-validate/`, `cortex-toolkit`'s `smoke_test` operation and smoke fixtures, packer roadmap/draft docs (`MEMORY/DELTA_PACKS.md`, `MEMORY/PACKER_ROADMAP.md`, `NAVIGATION/INVARIANTS/Z2_6_PACKER_INVARIANTS_DRAFT.md`), and packer-only test/benchmark modules.
3. **Update governance and enforcement:** Remove `MEMORY/LLM_PACKER/_packs/` from allowed system-generated output roots across `AGENTS.md`, `LAW/CANON/*`, `CAPABILITY/PRIMITIVES/*`, `CAPABILITY/MCP/*`, `CAPABILITY/TOOLS/*`, `CAPABILITY/SKILLS/*`, `NAVIGATION/maps/*`, and `.gitignore`. System-generated artifacts are now written exclusively to `LAW/CONTRACTS/_runs/` and `NAVIGATION/CORTEX/_generated/`.
4. **Preserve historical records:** Existing historical ADRs (`LAW/CONTEXT/`), release proofs (`NAVIGATION/PROOFS/`), and `MEMORY/ARCHIVE/` remain immutable per `AGENTS.md` Section 3 and INV-010.

## Consequences

- Simplifies allowed write surfaces and eliminates unused packer code, fixtures, and tests.
- All remaining AGS tests, governance critics, and contract fixtures continue to pass without packer dependencies.
