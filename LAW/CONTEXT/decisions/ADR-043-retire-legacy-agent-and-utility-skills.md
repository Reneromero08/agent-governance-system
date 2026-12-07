---
id: "ADR-043"
title: "Retire Legacy Agent Harness and Unused Utility Skills"
status: "Accepted"
date: "2026-12-03"
confidence: "High"
impact: "Low"
tags: ["governance", "skills", "agents", "retirement"]
---

# ADR-043: Retire Legacy Agent Harness and Unused Utility Skills

## Context

Several early skills and debug scratch scripts are no longer needed now that modern agents operate CLI workflows directly (and multiplexer orchestration is handled externally via `herdr`):

- `CAPABILITY/SKILLS/utilities/example-echo/` (sample stub skill)
- `CAPABILITY/SKILLS/utilities/coderabbit-comments/` (unused CodeRabbit PR helper)
- `CAPABILITY/SKILLS/agents/ant-worker/` (legacy CATALYTIC-DPT worker skill; previously referenced only as a file-copy fixture in MCP capability tests)
- `CAPABILITY/SKILLS/agents/hermes-harness/` (legacy Hermes orchestration harness)
- `CAPABILITY/SKILLS/agents/pi-harness/` + `.github/workflows/pi-harness-qualification.yml` (legacy Pi orchestration harness)
- `NAVIGATION/CORTEX/_debug_{cassettes,fts,fts2}.py` (Windows-path scratch debug scripts)

## Decision

1. **Remove retired skills, workflow, and debug scripts:** Remove the 5 skill directories, `.github/workflows/pi-harness-qualification.yml`, and the 3 `NAVIGATION/CORTEX/_debug_*.py` scripts (all preserved in Git history).
2. **Decouple MCP capability tests:** Replace `ant-worker/scripts/run.py` in `CAPABILITY/CONFIG/CAPABILITIES.json`, `CAPABILITY/CONFIG/CAPABILITY_PINS.json`, and `CAPABILITY/TESTBENCH/mcp-capability-tests/` with a self-contained deterministic `copy_adapter.py` test fixture (`adapter_spec_hash`: `9ea2e8b6355e15a29dd735da138cfeabe6be674754b66391ac826f3fc070c67d`).
3. **Clean governance and test references:** Remove obsolete raw-write exemptions in `test_no_raw_writes.py` and update `swarm_config.json`, `push_test_plan.py`, `CAPABILITY/MCP/QUICKSTART.md`, `LAW/CANON/CATALYTIC/DISTRIBUTED_PROOF_OF_THOUGHT.md`, `LAW/CANON/META/CODEBOOK.md`, `NAVIGATION/maps/CATALYTIC_DOMAINS.md`, and `NAVIGATION/maps/DATA_FLOW.md`.

## Consequences

- Shrinks active skill surface and removes unused CI qualification workflow and raw-write exemptions.
- Preserves full MCP capability registry, pinning, revocation, and tamper-detection test coverage via a dedicated self-contained test fixture.

> **Follow-up (2026-12-04, `7e5477ce`):** `CAPABILITY/MCP/QUICKSTART.md` was subsequently removed during MCP cleanup.
