---
id: "ADR-010"
title: "Authorized deletions with confirmation"
status: "Accepted"
date: "2025-12-21"
confidence: "High"
impact: "Medium"
tags: ["governance", "deletion"]
---

<!-- CONTENT_HASH: ca637f1858d83bba1d68e05b96c4c955f9f9cc34c5b7b6ef57d19e25894852ee -->

# ADR-010: Authorized deletions with confirmation

## Context

The prior rules prohibited deleting authored content. Users need the ability to
explicitly delete files (for example, redundant ADRs) without unnecessary friction,
while preserving safeguards against accidental loss.

## Decision

Allow deletion of authored content only when the user explicitly instructs the
deletion and confirms it when asked. CANON rules remain governed by INV-010, so
superseded canon rules must be archived instead of deleted.

## Alternatives considered

- Keep the blanket deletion prohibition.
- Allow deletions without confirmation (too risky).

## Rationale

Explicit instruction plus confirmation preserves safety while honoring user intent.
Separating CANON archiving requirements avoids violating invariants.

## Consequences

- Agents can delete non-canon authored content when explicitly instructed and confirmed.
- CANON rules still require archiving, not deletion.

## Enforcement

- Update `LAW/CANON/CONSTITUTION/CONTRACT.md` and `AGENTS.md` to allow deletions with confirmation.
- Enforced by `LAW/CANON/CONSTITUTION/CONTRACT.md` Rule 5 and `AGENTS.md` §3.

## Review triggers

- If deletion confirmations lead to unintended loss.
