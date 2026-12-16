---
id: "ADR-045"
title: "LAW/CONTRACTS/_runs Directory Hygiene Policy"
status: "Accepted"
date: "2026-12-03"
review_date: null
confidence: "High"
impact: "Low"
tags: ["governance", "hygiene", "runs", "artifacts"]
---

# ADR-045: `LAW/CONTRACTS/_runs` Directory Hygiene Policy

**Renumbered from:** `ADR-036` (2026-12-06, per ADR-046, to resolve an ID collision with immutable `LAW/CONTEXT/archive/ADR-036-exclude-memory-archive-from-packer.md` sealed in `v3.9.0`)
**Related:** ADR-001 (Build and Artifacts), ADR-015 (Logging Output Roots), INV-006 (Output Roots)

## Context

`LAW/CONTRACTS/_runs/` is the primary system-generated artifact root for MCP audit logs, catalytic run receipts, pipeline outputs, temporary test workspaces (`_tmp/`), and push verification tokens (`ALLOW_PUSH.token`). Without strict ignore and retention rules, transient runs accumulated gigabytes of untracked data locally and risked accidental commits of runtime logs or test fixtures.

## Decision

1. **Default-ignore transient runs:** Root `.gitignore` (`LAW/CONTRACTS/_runs/**` with explicit exceptions for `.gitkeep` and `_demos/**`) ensures new runtime outputs, logs, `_tmp/` scratch directories, and `ALLOW_PUSH.token` receipts are never accidentally staged.
2. **Explicit golden evidence exception:** Tracked golden fixtures and frozen verification bundles already committed under `LAW/CONTRACTS/_runs/` (e.g. `_demos/`, `phase6_*`, `frozen_artifact_*`) remain versioned; any new permanently frozen proof bundle must be added intentionally (`git add -f`) with SHA-256 verification.
3. **Retention and recovery.** Git ignore status says nothing about retention.
   Never clean the whole run store. Generic cleanup must skip it in every mode.
   - Review temporary test data under `_tmp/` separately. Check ownership,
     activity and unique outputs before requesting exact-path recoverable removal.
   - Preserve `delegate/`, `birdseye/`, audit logs, verification receipts,
     caches in use and unclassified runs until their owner reviews them.
   - Keep frozen evidence and original receipts intact. Verify a separate
     backup and its hashes before retiring unique local records. A Git clone
     cannot recover ignored state.

## Alternatives considered

- **Directory-local `LAW/CONTRACTS/_runs/.gitignore`:** Rejected in practice because root `.gitignore` (`LAW/CONTRACTS/_runs/**`) already governs the entire subtree centrally without risking shadowed rules.
- **Tracking runtime logs in git:** Rejected because ephemeral audit logs and test runs pollute history and break determinism.

## Rationale

Centralizing transient-run ignores in root `.gitignore` while explicitly preserving tracked golden fixtures keeps commits clean without breaking historical verification bundles.

## Consequences

- Prevents accidental staging of ephemeral logs, temporary pytest directories, and push tokens.
- Resolves the historical `ADR-036` numbering collision cleanly without altering `v3.9.0` archive history.

## Enforcement

- Root `.gitignore` lines governing `LAW/CONTRACTS/_runs/**`.
- `CAPABILITY/TOOLS/governance/critic.py` (`check_output_roots` and `check_log_output_roots`).

## Review triggers

- If a new permanent tracked evidence directory is added under `LAW/CONTRACTS/_runs/`.
