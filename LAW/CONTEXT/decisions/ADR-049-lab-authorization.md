---
id: "ADR-049"
title: "Local checkpoint and publication authority"
status: "Accepted"
date: "2026-12-16"
confidence: "High"
impact: "Medium"
tags: ["governance", "evidence"]
---

<!-- CONTENT_HASH: 4e3d3fbe634b7d3b3d8ca8fd95a6dd2d55017efddbe148408c2213536d773b33 -->

# ADR-049: Local checkpoint and publication authority

## Context

ADR-034 predates Lab isolation. ADR-047 names main both as a protected
branch and a place where verified Lab work may proceed. The owner approved
reconciling these records in the governance simplification audit.

## Decision

Amend ADR-034 and ADR-047 to apply ADR-040 by scope. Classify the staged
commit separately from the complete outgoing history.

| Operation | Authority and evidence |
| --- | --- |
| Pure Lab payload, including on main | Lead may commit after scoped review and normal hooks. Preserve measurements and receipts. |
| Ordinary feature branch checkpoint | Lead may commit verified in-scope changes. |
| Main work on main, boundary maintenance, protected governance changes | Explicit owner authorization covering the work and local commits. A named batch needs one approval. Keep each scope separate. |
| Push | Separate explicit approval. Linear Lab-only history uses the Lab hook. Main or mixed history needs a full receipt for the exact tip and base. Boundary maintenance also requires isolation acceptance. |

Workers leave Git to the lead. Stop on scope expansion or unexpected staged
paths. A passing gate grants no authority to publish, merge, tag, delete,
rewrite history, or create another checkout. Existing protections for those
operations remain in force. The no-op and deletion-only receipt exceptions
do not authorize deletion.

## Alternatives considered

Repeating approval per commit obscures real changes in scope.

## Rationale

A verified local checkpoint preserves work. Publication changes who can
access it. Scientific verification is separate from both.

## Consequences

Keep Lab, boundary and main changes in separate commits. A later Lab commit
does not remove the need to verify earlier outgoing main commits.

## Enforcement

Use the existing Git hooks and lab_scope.py. This decision changes no hook
or permission. Owner authority is checked by the lead.

## Review triggers

Review when scope classification or release evidence changes.
