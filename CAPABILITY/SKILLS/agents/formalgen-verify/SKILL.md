---
name: formalgen-verify
version: "0.1.0"
description: Verify THOUGHT/LAB/FORMALGEN mechanism consistency by invoking its Lab CLI through a subprocess contract boundary (check, graph, or certify) and normalizing the JSON verdict.
compatibility: all
disable-model-invocation: true
---

**required_canon_version:** >=3.0.0

# Skill: formalgen-verify

**Version:** 0.1.0

**Status:** Active

## Purpose

Expose the `THOUGHT/LAB/FORMALGEN` category-theoretic mechanism tooling to the
governed skill layer without violating the ARCH-001 layer boundary. The skill
never imports from `THOUGHT.*`; it shells out to
`THOUGHT/LAB/FORMALGEN/cli.py` via `subprocess.run(...)` from the project root
and normalizes the JSON verdict into a deterministic report.

## Trigger

Use when:
- You need to certify a single FormalGen mechanism (for example
  `cat_cas_xor_tape`).
- You need the compositional mechanism graph to confirm bridge feasibility.
- You need a fast typed/joint-feasibility check for one or more mechanisms
  before composing them.

## Inputs

JSON object:
- `action` (string, optional): one of `check`, `graph`, `certify`.
  Defaults to `certify`.
- `target` (string or list of strings):
  - Required for `certify`: a mechanism id or a `.mechanism.json` path.
  - Optional for `check`: one or more mechanism ids or paths.
  - Ignored/optional for `graph`.

## Outputs

JSON object written through `GuardedWriter`:
- `action` (string): the executed CLI action.
- `target` (string, list of strings, or `null`): normalized request target.
- `passed` (boolean): CLI exit code is `0` and the CLI verdict is not a
  failure.
- `exit_code` (integer): CLI process exit code (`127` when `cli.py` is
  missing, `124` on timeout).
- `result` (object): the parsed CLI JSON payload, or a structured error dict
  (`cli_missing`, `timeout`, `invalid_json`, `invalid_target`,
  `subprocess_error`).

## Constraints

- **ARCH-001:** no `THOUGHT.*` imports. The Lab CLI is reached only through
  `subprocess.run([sys.executable, str(cli_path), ...], capture_output=True,
  text=True, cwd=str(PROJECT_ROOT), timeout=60)`.
- Deterministic output: parsed JSON re-serialized with sorted keys; the skill
  adds no volatile Lean version or timing fields of its own.
- Writes go exclusively through `GuardedWriter`; no raw file writes.
- The fixture requires SciPy from `requirements.txt` and the Lean version in
  `THOUGHT/LAB/CAT_CAS/_lib/lean/lean-toolchain`. Set `THOUGHT_LEAN_BIN`
  to the executable if the CLI cannot discover it.
- `validate.py` checks the wrapper verdict, action, target and exit code.
  Successful certification also requires the CLI's own `passed` and
  `lean_kernel_verified` flags. A static audit alone fails.

## Implementation

`run.py` validates the request, builds the CLI argument vector
(`cli.py <action> [target] --json`), parses stdout, and writes the normalized
verdict. Missing CLI binaries and timeouts are reported honestly as failures
rather than raising.

## Fixtures

- `fixtures/basic/` - `certify cat_cas_xor_tape`, a fast deterministic
  single-mechanism certification.

**required_canon_version:** >=3.0.0
