---
name: correct-escalate
version: "0.1.0"
description: Rank a mistake fix on the 5-rung escalation ladder, enforce the historical-bug proof requirement, and only allow prose as a last resort.
compatibility: all
disable-model-invocation: true
---

**required_canon_version:** >=3.0.0

# Skill: correct-escalate

**Version:** 0.1.0

**Status:** Active

## Purpose

Implements the Lauren Tan `/correct` Mistake Escalation Ladder. A fix must be
placed on the lowest deterministic rung that actually prevents recurrence.
Prose documentation is the last resort and is only permitted when every lower
rung is demonstrably infeasible.

## Trigger

Use when:
- A recurring mistake needs a durable corrective guardrail.
- A proposed fix is prose-only and must be justified.
- You need to prove a change would have caught a real historical bug.

## Inputs

JSON object:
- `mistake_id` (string): stable identifier for the mistake.
- `symptom` (string): observable failure.
- `root_cause` (string): diagnosed cause.
- `proposed_layer` (string): one of `architecture`, `types`,
  `diagnostic_lint`, `behavior_test`, `prose_last_resort`.
- `lower_layers_infeasible_reason` (string, optional): required when
  `proposed_layer` is `prose_last_resort`.
- `caught_historical_bug` (boolean): must be `true` (Tan Proof Requirement).
- `guardrail_ref` (string): reference to the enforcing guardrail.
- `obsolete_prose_refs` (list of strings): prose that becomes obsolete.

## Outputs

JSON object:
- `mistake_id` (string)
- `proposed_layer` (string)
- `ladder_rank` (integer): 1=`architecture` ... 5=`prose_last_resort`.
- `accepted` (boolean)
- `rejection_reasons` (list of strings)
- `prune_prose_candidates` (list of strings, sorted, de-duplicated)
- `escalation_verdict` (string): `APPROVED_DETERMINISTIC`,
  `APPROVED_PROSE_FALLBACK`, or `REJECTED`.

## Constraints

- Rejects when `caught_historical_bug` is not exactly `true`.
- Rejects `prose_last_resort` without a non-empty
  `lower_layers_infeasible_reason`.
- Deterministic output; no filesystem writes except the guarded output file.

## Implementation

`run.py` evaluates the ladder ranking, proof requirement, and prose fallback
gate, then writes the structured verdict through `GuardedWriter`.

## Fixtures

- `fixtures/basic/` - approved deterministic (`types`) fix.

**required_canon_version:** >=3.0.0
