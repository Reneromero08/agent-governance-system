---
id: "ADR-048"
title: "Protect durable local run records"
status: "Accepted"
date: "2026-12-16"
confidence: "High"
impact: "Medium"
tags: ["governance", "evidence"]
---

<!-- CONTENT_HASH: 9561371ef4291f4c3b3c31d1a5388feb24cbdff90b5f5d61b12cb8d155b08586 -->

# ADR-048: Protect durable local run records

## Context

Delegation and Birdseye now retain resume handles in ignored storage.
The owner requested protection against blanket cleanup during the governance audit.

## Decision

Amend ADR-045 under ADR-016. Exclude the entire run store from generic
cleanup. Review temporary candidates independently with their owners.

## Alternatives considered

A list of known exceptions would miss new producers.

## Rationale

Ignored files can be the only copy. Git cannot restore them.

## Consequences

Temporary output may accumulate until reviewed. No data is moved by this decision.

## Enforcement

The cleanup tool and its regression test cover ordinary and aggressive modes.

## Review triggers

Revisit when the location or ownership of runtime storage changes.
