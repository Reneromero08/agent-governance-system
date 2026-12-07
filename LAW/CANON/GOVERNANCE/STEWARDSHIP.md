# Stewardship & Engineering Standards

This document defines human escalation boundaries when governance is ambiguous or broken, plus mandatory engineering practices for all AGS code.

## Authority & Escalation Boundaries

| Entity | CAN Do | CANNOT Do |
|--------|--------|-----------|
| **Human (Sovereign / Steward)** | Approve commits/pushes, resolve canon conflicts (`CONTRACT.md`), lift `.quarantine`, execute constitutional reset, invoke `MASTER_OVERRIDE` | — |
| **Agent (Instrument)** | Execute skills, edit scoped code, propose ADRs, query governance via MCP, run validation, report blockers | Modify `LAW/CANON/` or existing `LAW/CONTEXT/` without ceremony, lift `.quarantine`, commit/push without explicit approval, ignore `critic.py` or fixture failures |

### Escalation Procedure
1. **Ambiguity / Unresolvable Canon Conflict:** Follow `LAW/CANON/CONSTITUTION/CONTRACT.md` (Authority Gradient & Same-Level Tie-Breakers). If unresolved, stop and ask the user.
2. **Critic / Fixture Failure:** Stop, diagnose root cause, fix within scope, re-verify (`INV-019`).
3. **Quarantine / Constitutional Crisis:** Stop immediately and follow `LAW/CANON/GOVERNANCE/CRISIS.md`. Log emergency steward actions to `LAW/CONTRACTS/_runs/steward_logs/steward-actions.log` (`ADR-015`).

## Engineering Culture (Mandatory Practices)

1. **No bare `except:`:** Always catch specific exception types (e.g., `except (ValueError, KeyError) as exc:`). Bare excepts mask critical bugs.
2. **Atomic writes:** Write to a temp file in the target directory and atomically swap via `os.replace()` (or use `GuardedWriter`) so crashes never corrupt state.
3. **Headless execution:** Never spawn visible terminal windows (`ADR-029`, `INV-012`). Enforced mechanically by `CAPABILITY/TOOLS/governance/critic.py` (`check_terminal_spawning`).
4. **Deterministic outputs:** Use `sort_keys=True` in canonical JSON, deterministic iteration order, and inject or omit timestamps.
5. **Safety caps:** Bound all loops, subprocess timeouts, frame sizes, and output caps explicitly.
6. **Database hygiene:** Use context managers, `conn.row_factory = sqlite3.Row`, parameterized queries, and explicit `commit()`.
7. **Never bypass hooks casually:** Do not use `git commit --no-verify` to hide failures; fix the root cause. Emergency `--no-verify` requires all 4 conditions in `AGENTS.md` §11.3 (tests verified passing, documented reason, explicit user approval, justification in commit message).
8. **Cross-platform scripts:** Support Linux and Windows cleanly (use `Path.as_posix()`, probe `.venv-linux/bin/python` / `.venv/bin/python` / `python3` / `python`).
9. **Interface regression tests:** Whenever Module A depends on Module B's contract, cover the interface in `CAPABILITY/TESTBENCH/`.
10. **Amend over pollute:** Keep commit history clean and architectural; avoid `fix1`, `fix2`, `fix3` noise.
11. **Repository hygiene:** System logs go under `LAW/CONTRACTS/_runs/<purpose>_logs/` (`ADR-015`), disposable scratch under `_tmp/` (`INV-014`), and temp/cache files remain gitignored.
