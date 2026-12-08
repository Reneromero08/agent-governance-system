---
name: prose-ablation
version: "0.1.0"
description: Blinded 3-arm prose ablation planner and cross-family judge scorer comparing full, domain-only, and minimal-root prose pass rates.
compatibility: all
disable-model-invocation: true
---

**required_canon_version:** >=3.0.0

# Skill: prose-ablation

**Version:** 0.1.0

**Status:** Active

## Purpose

Implements the Lauren Tan `/no-prose` blinded 3-arm prose ablation. Prose is
guilty until proven load-bearing. In `plan` mode the skill builds a deterministic
blinded arm schedule and inventories prose targets. In `score` mode it compares
pass rates for the full prose arm, a domain-only arm, and a minimal-root arm,
then recommends pruning or retaining prose.

## Trigger

Use when:
- Prose documentation may be redundant with types, tests, or lint.
- You need a blinded A/B/C ablation schedule keyed by a seed.
- You need a cross-family judge's pass-rate comparison before pruning docs.

## Inputs

JSON object:
- `mode` (string): `plan` or `score`.
- `author_family` (string): family of the prose author.
- `judge_family` (string): family of the judge (must differ from author).
- `seed` (integer, default `42`): controls the deterministic blinded mapping.
- `threshold_lift` (float, default `0.05`): minimum pass-rate lift to retain.
- `prose_targets` (list of strings, `plan` mode): files to inventory read-only.
- `arm_scores` (object, `score` mode): `arm_full`, `arm_domain_only`,
  `arm_minimal_root` -> pass rates in `[0, 1]`.

## Outputs

`plan` mode:
- `blind_schedule` (object): `blind_A`, `blind_B`, `blind_C` mapped to shuffled
  arms.
- `prose_inventory` (list): per-target `path`, `exists`, `lines`, `bytes`.
- `cross_family_judge`, `judge_valid`, `accepted`, `rejection_reasons`.

`score` mode:
- `full_vs_minimal_lift` (float)
- `domain_vs_minimal_lift` (float)
- `recommendation` (string): `PRUNE_TO_MINIMAL`, `PRUNE_TO_DOMAIN_ONLY`, or
  `RETAIN_FULL`.
- `cross_family_judge`, `judge_valid`, `accepted`, `rejection_reasons`.

## Constraints

- Same-family judges are rejected (`judge_valid = false`, `accepted = false`).
- `plan` mode only reads target files for line/byte counts.
- Deterministic for a given `seed` and input.
- Writes only the guarded output file.

## Implementation

`run.py` uses `random.Random(seed)` for the blinded schedule, read-only
inventory of prose targets, and deterministic lift arithmetic for scoring, then
writes through `GuardedWriter`.

## Fixtures

- `fixtures/basic/` - `plan` mode with a cross-family judge.

**required_canon_version:** >=3.0.0
