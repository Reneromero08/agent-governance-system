# Verification Protocol

**Status:** CANON  
**Applies to:** Any task modifying production code, enforcement primitives, receipts, fixtures, tests, schemas, or governance gates.  
**Exemptions:** Pure documentation changes (`LAW/CANON/*`, `LAW/CONTEXT/*`, `INBOX/*`) unless modifying enforcement logic.  
**Goal:** Make correctness mechanical. Every completion claim must be reproducible from verbatim command outputs and receipts.

## Core Principles

A catalytic system runs on **mechanical truth**, not narrative (`INV-013`, `INV-015`, `INV-016`–`INV-020`):
- **Operationalized Invariants:** This protocol enforces **`INV-016`** (No Verification Without Execution), **`INV-017`** (Proof Must Be Recorded Verbatim), **`INV-018`** (Tests Are Hard Gates — no "warn but pass" scanners), **`INV-019`** (Deterministic Stop Conditions — fix → re-run → record until pass or `BLOCKED`), and **`INV-020`** (Clean-State Discipline).
- **Receipted Efficiency / Compression Claims** *(extracted from archived Semiotic Foundation Art. V)*: Any claim of compression, speedup, or token savings MUST cite verifiable input/output hashes, measurement method, and reproduction command; stacked multi-layer claims (`L1 → L2 → L3 → L4`) MUST chain layer receipts rather than multiplying unmeasured estimates.

## Definition of Done

A task is **VERIFIED COMPLETE** only when ALL hold:
1. **Scope respected** — no modifications outside allowed paths.
2. **Clean-state check passed** — `git status` shows only scoped changes (`INV-020`).
3. **All required tests pass** — exact commands executed with `0` failures, `0` skips (`INV-016`, `INV-018`).
4. **All required audits pass** — `critic.py`, `runner.py`, `verify_governance.py`, and any task-specific hard gates exit `0`.
5. **Proof recorded verbatim** — outputs recorded inline or in `LAW/CONTRACTS/_runs/` logs with SHA-256 + byte size + head/tail excerpts (`INV-017`).

Otherwise the status is **PARTIAL** or **BLOCKED**. Never use "complete/done/verified" unless status is **VERIFIED COMPLETE**.

## Proof vs. Human-Facing Reports

- **Machine-generated raw proof logs & JSON receipts:** `LAW/CONTRACTS/_runs/` (`LOGS/`, `RECEIPTS/`).
- **Human-facing implementation & audit reports:** `INBOX/MM-DD-YYYY-HH-MM_DESCRIPTIVE_TITLE.md` (per `LAW/CANON/POLICY/DOCUMENT_POLICY.md`), referencing verbatim command outputs or `_runs/` log SHA-256 digests.

## Mandatory Verification Loop

1. **STEP 0 — CLEAN STATE:** Run `git status`. Stop and report if unrelated diffs exist.
2. **STEP 1 — RUN REQUIRED TESTS:** Run exact test commands (`push_test_plan.py` / `pytest`) and record full outputs + exit codes verbatim.
3. **STEP 2 — FIX ON FAILURE:** Fix strictly within scope, re-run the same commands, record new outputs, and repeat until pass or report `BLOCKED` with exact constraint.
4. **STEP 3 — RUN REQUIRED AUDITS:**
   - `python CAPABILITY/TOOLS/governance/critic.py --verbose`
   - `python CAPABILITY/MCP/verify_governance.py`
   - `python LAW/CONTRACTS/runner.py`
   - `python CAPABILITY/AUDIT/root_audit.py --verbose` (when modifying output-root or CAS code)
5. **STEP 4 — FINAL REPORT:** Include `git status`, changed files, exact commands, verbatim outputs (or `_runs/` log path + size + SHA-256 + head/tail), and final status (`VERIFIED COMPLETE | PARTIAL | BLOCKED`).

## Gate Test Requirements & Forbidden Anti-Patterns

Every enforcement change MUST include a gate test that fails when the forbidden condition exists and passes only when absent. The following are forbidden (`INV-018`):
- A scanner or test that prints violations while exiting `0`.
- A test file outside pytest collection or with zero assertions.
- Claiming "tests pass" without verbatim outputs, running a weaker suite than required, or mutating scope to hide failures.
