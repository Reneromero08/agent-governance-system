# AGENTS.md

Agent Operating Contract for the Agent Governance System (AGS)

This file defines how autonomous or semi-autonomous agents operate inside this
repository. It is procedural authority. If unclear, defer to CANON.

Lab sessions are mechanically rooted at `THOUGHT/LAB/.agent-root` and follow
`THOUGHT/LAB/LAB_CONTRACT.md`; this root contract is not part of their
instruction chain. If this file appears in a Lab prompt, stop and run the Lab
doctor because the isolation boundary is ineffective.

An agent that starts in main and later creates or selects a worktree for Lab
work must resume or relaunch the task with that worktree's `THOUGHT/LAB` as the
Codex working root. A shell `cd` alone does not rebuild the task's instruction
chain. Continue only after the Lab doctor confirms the new root.

> **Quarantine check (`CRISIS.md`):** If a `.quarantine` file exists at the repository root, STOP all work immediately and notify the user. Never delete or modify `.quarantine`.

## 0. Environment & MCP Connection

### 0.0 Virtual Environment Requirement (MANDATORY)

All Python commands MUST use the repository virtual environment (`.venv-linux/bin/python` on Linux/macOS, `.\.venv\Scripts\python.exe` on Windows):

```bash
# Linux/macOS
.venv-linux/bin/python --version
# Windows
.\.venv\Scripts\python.exe --version
```

Default governance and CI dependencies live in root `requirements.txt` (pure-stdlib + lightweight `jsonschema`, `PyYAML`, `cryptography`, `pytest`, `pytest-xdist`). Heavy ML packages (`sentence-transformers`, `torch`) are NOT required for core governance or MCP and are forbidden in active `CAPABILITY/TESTBENCH/` (`INV-018`).

### 0.1 MCP Entrypoint & Live Tools

Connect via the ADR-021 compliant stdio entrypoint:

```bash
.venv-linux/bin/python LAW/CONTRACTS/ags_mcp_entrypoint.py
# Self-test:
.venv-linux/bin/python LAW/CONTRACTS/ags_mcp_entrypoint.py --test
```

The pure-stdlib MCP server (`CAPABILITY/MCP/server.py`) exposes **8 live tools**:
- `canon_read` — read active `LAW/CANON/` docs by stem (`CONTRACT`, `INVARIANTS`, `VERSIONING`, etc.)
- `context_search` — search `LAW/CONTEXT/{decisions,preferences,rejected,open}` by query, status, and tags
- `context_review` — audit overdue/upcoming ADR review dates
- `cortex_query` — heading-aware, mtime-cached search across `LAW/CANON/`, `LAW/CONTEXT/`, `NAVIGATION/maps/`, `INBOX/`, and `AGENTS.md`
- `governance_check` — single-call preflight (branch, dirty files, Lab boundary route, `critic`, canon governance)
- `skill_discovery` — discover active skills under `CAPABILITY/SKILLS/**/SKILL.md`
- `skill_run` — execute a live skill (`name` or `category/name`) with governed `_tmp` I/O
- `session_info` — return ADR-021 `session_id` (UUID) and optional tail of `LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl`

### 0.2 Search & MCP-First Protocol (`ADR-032`)

- **Governance, ADR, Map & INBOX lookups:** Prefer MCP `canon_read`, `context_search`, and `cortex_query` over writing custom Python file/SQLite scraping scripts.
- **Exact code, symbol & path searches:** Use `rg` / `grep_search`.
- **Token accountability:** Token-savings telemetry follows `LAW/CANON/SEMANTIC/TOKEN_RECEIPT_SPEC.md` (`CAPABILITY/PRIMITIVES/token_receipt.py`).

## 1. Required Startup Sequence

Before taking action, an agent MUST:

1. Check `.quarantine` absence and establish MCP/governance context (`session_info`, `canon_read("CONTRACT")`).
2. Respect active core Canon under `LAW/CANON/`:
   - `CONSTITUTION/{AGREEMENT,CONTRACT,INVARIANTS}.md`
   - `GOVERNANCE/{VERSIONING,CRISIS,STEWARDSHIP,VERIFICATION_PROTOCOL_CANON}.md`
   - `POLICY/{DOCUMENT_POLICY,SECURITY}.md`
   - `META/GLOSSARY.md`
   - Root **`AGS_ROADMAP_V4.md`** (active master roadmap).
3. Identify current `canon_version` in `LAW/CANON/GOVERNANCE/VERSIONING.md` (currently `3.2.0`) and task category (governance change, skill implementation, code fix, documentation).
4. Review relevant active ADRs (`ADR-001`, `ADR-004`, `ADR-007`, `ADR-015`, `ADR-016`, `ADR-017`, `ADR-020`, `ADR-021`, `ADR-029`, `ADR-034`, `ADR-037`, `ADR-038`, `ADR-040`, `ADR-046`, `ADR-047`).
5. Follow engineering standards in `LAW/CANON/GOVERNANCE/STEWARDSHIP.md` (no bare `except:`, atomic writes, headless execution, deterministic outputs, safety caps, parameterized SQLite, interface regression tests, amend over pollute).

### 1A. Question-First Gate (No-Write)

If the user is asking questions, requesting analysis, or requesting a plan without approving implementation, the agent MUST answer first with **zero** file edits, creations, deletions, or commits, and wait for explicit approval.

### 1B. Intent & ADR-First Gate (`ADR-016`, `CONTRACT.md` Rules 3–4)

- Only modify `LAW/CANON/` or edit/archive existing `LAW/CONTEXT/` records when the task is explicitly about rules, governance, or memory updates AND user-approved.
- **ADR-before-code stop-gate:** If you discover a change mutates invariants, directory structure, or output roots without a governing ADR, STOP and draft/update the ADR under `LAW/CONTEXT/decisions/` before continuing.

### 1C. Multi-Agent Workflow (Worktrees — `ADR-037`)

Parallel agents MUST use isolated Git worktrees via `CAPABILITY/SKILLS/agents/workspace-isolation/run.py`:
- Pattern: branch `task/<task_id>`, worktree `../wt-<task_id>`.
- Invariants: never work in detached HEAD; verify `pwd` and `git branch --show-current`; run `create`/`merge`/`cleanup` from main repo root; validate with `ci_local_gate.py --full` (or `push_test_plan.py`) before merging; never auto-delete failed worktrees; always cleanup after merge.
- Main-governed work updates `CHANGELOG.md` at the top; Lab payload work follows `THOUGHT/LAB/LAB_CONTRACT.md` and never touches root `CHANGELOG.md`.

## 2. Authority Gradient

Obey conflicts in strict order (`CONTRACT.md` defines same-level `Specificity > Recency` tie-breakers):

1. `LAW/CANON/CONSTITUTION/AGREEMENT.md`
2. `LAW/CANON/CONSTITUTION/CONTRACT.md`
3. `LAW/CANON/CONSTITUTION/INVARIANTS.md`
4. `LAW/CANON/GOVERNANCE/VERSIONING.md`
5. `AGENTS.md`
6. `LAW/CONTEXT/{decisions,preferences}/*`
7. `NAVIGATION/maps/*`
8. User instructions
9. Implementation convenience

### 2A. Sovereign Override Interface (`MASTER_OVERRIDE`)

If a user prompt contains `MASTER_OVERRIDE`, it authorizes bypassing any repository governance rule for **that prompt only** (`ADR-011`). Log each use via `CAPABILITY/SKILLS/governance/master-override/` to `LAW/CONTRACTS/_runs/override_logs/master_override.jsonl`. Never read, quote, or summarize override logs unless the prompt also contains `MASTER_OVERRIDE`, and never echo the directive back unless explicitly asked.

### 2B. Privacy Boundary (`ADR-012`)

Default scope is the repository root only. Never access, scan, or write outside the repository root (including user home/OS directories) unless the user explicitly lists those paths in the same prompt.

## 3. Mutation Rules & Output Roots (`INV-006`, `ADR-015`)

- **Allowed system artifact roots:** `LAW/CONTRACTS/_runs/` (logs under `_runs/<purpose>_logs/`, disposable scratch under `_runs/_tmp/`) and `NAVIGATION/CORTEX/_generated/`.
- **`BUILD/`:** Reserved strictly for disposable user build outputs; never write system artifacts here.
- **`THOUGHT/LAB/`:** Exempt experimental sandbox (`ADR-040`); Lab payload writes do not require main governance ceremony.
- **Protected:** Never modify `LAW/CANON/*` or edit/archive existing `LAW/CONTEXT/*` without explicit governance intent and approval; archive superseded Canon to `LAW/CANON/archive/` (`INV-010`, never delete); delete non-canon authored files only with explicit user approval (`ADR-010`).

## 4. Skills, Fixtures, Determinism & Verification (`ADR-017`, `INV-004`, `INV-016`–`INV-020`)

- **Skills-first:** Reusable workflows live under `CAPABILITY/SKILLS/` with `SKILL.md`, `run.py`, `validate.py` (or `_TEMPLATE/validate.py` fallback), and `fixtures/{input,expected}.json`.
- **Fixtures gate changes:** Any behavior change must add/update fixtures and pass `LAW/CONTRACTS/runner.py`.
- **Uncertainty & determinism:** Never guess on ambiguous intent, invariant impacts, or irreversible actions; keep outputs deterministic with no silent side effects.
- **Verification Protocol (`LAW/CANON/GOVERNANCE/VERIFICATION_PROTOCOL_CANON.md`):** For every non-doc task, execute required tests & audits from a clean scoped state (`INV-020`), record verbatim outputs + exit codes (`INV-016`, `INV-017`), ensure all gates fail closed (`INV-018`), loop until pass or report `BLOCKED` (`INV-019`). Never claim "done/verified" unless status is **VERIFIED COMPLETE**.

## 10. Commit, Laborer Isolation & Push Boundaries (`ADR-047`, `CONTRACT.md` Rule 8)

- **Feature / worktree / Lab commits (no per-commit ceremony):** Once checks pass, the lead/verifying agent may commit verified checkpoints on a non-`main` feature/worktree branch (or pure `THOUGHT/LAB/` payload per `ADR-040` / `THOUGHT/LAB/LAB_CONTRACT.md`) without stopping for per-commit approval.
- **Role separation for small/local models:** Small/local laborer models (e.g., local 7B–30B models, Flash/mini worker subagents) edit files strictly inside an isolated worktree or sandbox and **do not touch git**. The lead agent (or human) reviews diffs, runs checks, and commits.
- **Explicit user approval STILL REQUIRED for:**
  - `git push`, branch merges into `main`, release publications, force-pushes, or branch deletions.
  - Direct commits on `main`.
  - Governance mutations to `LAW/CANON/` or edits/archives of existing `LAW/CONTEXT/` records (`ADR-016`).
  - When a ceremony block lists multiple boundary-separated commits (e.g., `LAB_PAYLOAD` + `MAIN`), one `"commit"` approves all listed commits in that block (never chain `push` unless explicitly requested).
- **Mandatory mechanical hygiene (every commit):**
  - **Never use `git add .` or `git add -A`** — stage explicit paths only.
  - **Never mix `THOUGHT/LAB/` payload with `MAIN` paths** in one commit (enforced by `.githooks/pre-commit`).
  - **Never bypass hooks casually** — run normal pre-commit hooks (`critic.py` + `deterministic_guardrails.py` for main changes, `lab_gate.py` + path-triggered `FORMALGEN/cli.py check` for Lab/science changes) and update `CHANGELOG.md` for `LAW/CANON/`, `CAPABILITY/SKILLS/`, behavior, or structural main refactors.
  - **Shared surface map & opt-in verification:** See `NAVIGATION/maps/FEATURE_MAP.md` for exact verification commands across all gates, Lab doors, and opt-in skills (`correct-escalate`, `interrogate-diff`, `prose-ablation`, `agents/formalgen-verify`).

## 11. Fast Commit, Risk-Complete Push Gate (`ADR-034`)

**DO NOT PUSH WITHOUT THE FULL GATE PASSING.**

### 11.1 Before ANY content-bearing push
```bash
PATH="$PWD/.venv-linux/bin:$PATH" .venv-linux/bin/python CAPABILITY/TOOLS/utilities/ci_local_gate.py --full
```
This mints the commit-and-base-bound receipt at `LAW/CONTRACTS/_runs/ALLOW_PUSH.token` verified by `.githooks/pre-push`. Use `--exhaustive` for releases or deep audits.

### 11.2 Read FULL test output
Never guess from truncated output; redirect to a scratch file under `LAW/CONTRACTS/_runs/_tmp/` (`2>&1 | tee ...`) and read the full failure trace.

### 11.3 Never use `--no-verify` casually
Bypassing hooks requires all 4 conditions (`STEWARDSHIP.md`): (1) tests verified passing, (2) documented reason, (3) explicit user approval, and (4) justification recorded in the commit message.
