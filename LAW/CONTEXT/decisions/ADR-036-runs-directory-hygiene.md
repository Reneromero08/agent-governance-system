---
id: "ADR-036"
title: "LAW/CONTRACTS/_runs Directory Hygiene Policy"
status: "Accepted"
date: "2026-12-03"
confidence: "High"
impact: "Low"
tags: ["governance", "hygiene", "runs", "artifacts"]
---

# ADR-036: `LAW/CONTRACTS/_runs` Directory Hygiene Policy

**Completes:** Phase 5 of the `LAW/` Refactoring Roadmap (`INBOX/roadmaps/01-07-2026_LAW_REFACTORING_ROADMAP.md`)
**Related:** ADR-001 (Build and Artifacts), ADR-015 (Logging Output Roots), INV-006 (Output Roots)

## Context

`LAW/CONTRACTS/_runs/` is the primary system-generated artifact root for MCP audit logs, catalytic run receipts, pipeline outputs, temporary test workspaces (`_tmp/`), and push verification tokens (`ALLOW_PUSH.token`). Without a directory-local `.gitignore` and retention rule, transient runs accumulated gigabytes of untracked data locally and risked accidental commits of runtime logs or test fixtures.

## Decision

1. **Default-ignore transient runs:** Maintain `LAW/CONTRACTS/_runs/.gitignore` (`*`, `!.gitignore`, `!.gitkeep`) so new runtime outputs, logs, `_tmp/` scratch directories, and `ALLOW_PUSH.token` receipts are never accidentally staged.
2. **Explicit golden evidence exception:** Tracked golden fixtures and frozen verification bundles already committed under `LAW/CONTRACTS/_runs/` (e.g. `_demos/`, `phase6_*`, `frozen_artifact_*`) remain versioned; any new permanently frozen proof bundle must be added intentionally (`git add -f`) with SHA-256 verification.
3. **Retention & cleanup:** Transient untracked outputs under `LAW/CONTRACTS/_runs/` are disposable and may be archived or pruned (`git clean -fdx LAW/CONTRACTS/_runs`) at any time without affecting tracked fixtures.

## Consequences

- Prevents accidental staging of ephemeral logs, temporary pytest directories, and push tokens.
- Closes the final remaining phase (Phase 5) of the `LAW/` Refactoring Roadmap and fills the ADR numbering gap between ADR-035 and ADR-037.
