---
name: interrogate-diff
version: "0.1.0"
description: Proof-only adversarial review that drops speculative findings and keeps only critiques backed by a failing reproduction command, with a cross-family reviewer check.
compatibility: all
disable-model-invocation: true
---

**required_canon_version:** >=3.0.0

# Skill: interrogate-diff

**Version:** 0.1.0

**Status:** Active

## Purpose

Implements the Lauren Tan `/interrogate` Proof-Only Adversarial Review. A
review finding survives only when a concrete reproduction command fails. Titles,
severities, and confident prose are not evidence. The skill also enforces a
cross-family reviewer check so a model never certifies its own family's diff.

## Trigger

Use when:
- Reviewing a diff where reviewers tend to raise speculative concerns.
- You need a machine-checkable split between proven bugs and speculation.
- You need a deterministic artifact hash over the surviving findings.

## Inputs

JSON object:
- `target_ref` (string): the reviewed target (diff, commit, or path).
- `reviewer_model_family` (string): family of the reviewing model.
- `author_model_family` (string): family of the authoring model.
- `execute_commands` (boolean, default `false`): when `true`, run each
  `repro_cmd` with `subprocess.run(shlex.split(cmd), cwd=PROJECT_ROOT,
  timeout=10, capture_output=True, text=True)` (never `shell=True`).
- `findings` (list of objects):
  - `id` (string)
  - `title` (string)
  - `severity` (string)
  - `repro_cmd` (string)
  - `repro_exit_code` (integer, optional)
  - `repro_evidence` (string, optional)

## Outputs

JSON object:
- `target_ref` (string)
- `reviewer_model_family` (string)
- `author_model_family` (string)
- `execute_commands` (boolean)
- `cross_family_verified` (boolean)
- `survived_findings` (list of normalized findings)
- `discarded_speculation` (list of normalized findings with `discard_reason`)
- `survived_count` (integer)
- `discarded_count` (integer)
- `artifact_sha256` (string): SHA-256 over canonical JSON of
  `survived_findings`.

## Constraints

- Never uses `shell=True`.
- Dry-run mode keeps a finding only when `repro_cmd` is non-empty AND
  `repro_exit_code` is a non-zero integer.
- Execution mode keeps a finding only when the command actually exits non-zero.
- Deterministic output ordering and hashing.

## Implementation

`run.py` performs the cross-family check, the proof filter, and the canonical
SHA-256 artifact hash, then writes the result through `GuardedWriter`.

## Fixtures

- `fixtures/basic/` - safe dry-run with one proven finding and one speculative
  finding.

**required_canon_version:** >=3.0.0
