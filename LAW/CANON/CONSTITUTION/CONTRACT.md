# Canon Contract

> **Driven by The Living Formula (`@F0`, `ADR-∞`).**
> The Formula defines the *Direction*. This Contract defines the *Boundaries*.

This document defines the non-negotiable operational rules, conflict arbitration tie-breakers, and authority gradient for the Agent Governance System (AGS).

## Non-negotiable rules

1. **Text outranks code.** The canon (`LAW/CANON/`) defines the working spec for this repository; implementation must follow.
2. **Human-facing reports & INBOX discipline.** All human-facing implementation reports, research reports, and review deliverables MUST be written to `INBOX/MM-DD-YYYY-HH-MM_DESCRIPTIVE_TITLE.md` with YAML frontmatter and `<!-- CONTENT_HASH: <sha256> -->` per `LAW/CANON/POLICY/DOCUMENT_POLICY.md`. Reports MUST include agent identity, date, what was built, real vs. simulated confirmation, and verbatim verification metrics. ADRs live in `LAW/CONTEXT/decisions/`; the active master roadmap lives at root `AGS_ROADMAP_V4.md`.
3. **No behavior change without ceremony (ADR-first gate).** Any structural or governance change MUST:
   - draft or update an ADR under `LAW/CONTEXT/decisions/` **before** mutating invariants, directory structure, or output roots (stop immediately if an ADR is missing);
   - add or update appropriate fixtures and tests;
   - update affected canon and module documentation (`NAVIGATION/`, `CAPABILITY/`, `MEMORY/`), not only `AGENTS.md` and `CONTRACT.md`;
   - record the change in `CHANGELOG.md` within the same commit.
4. **Intent-gated canon and context edits.** `LAW/CANON/` is a working spec updated only during explicit governance/rule tasks. `LAW/CONTEXT/` is append-first; editing or archiving existing records requires explicit user instruction AND explicit governance task intent (`ADR-016`, enforced by `critic.py`). Deleting non-canon authored content requires explicit user instruction and confirmation (`ADR-010`); superseded canon rules MUST be archived to `LAW/CANON/archive/` (`INV-010`), never deleted.
5. **Stable token grammar.** Tokens defined in `LAW/CANON/META/GLOSSARY.md` form a stable API (`INV-002`). Changes require a major version bump and deprecation cycle.
6. **Determinism.** Given the same inputs and canon, the system must produce the same outputs (`INV-005`).
7. **Output roots & Lab exemption.** System-generated artifacts must be written only to `LAW/CONTRACTS/_runs/` or `NAVIGATION/CORTEX/_generated/` (`INV-006`). `BUILD/` is reserved for disposable user build outputs. All system logs live under `LAW/CONTRACTS/_runs/<purpose>_logs/` (`ADR-015`).
   - **`THOUGHT/LAB/` exemption:** `THOUGHT/LAB/` is explicitly exempt from main output-root ceremony (`ADR-040`). Agents may freely create, modify, and delete Lab payload files when directed by the user without `MASTER_OVERRIDE`.
8. **Commit, laborer isolation & push boundaries (`ADR-047`).** Local commits by a lead/verifying agent on a feature/worktree branch or pure `THOUGHT/LAB/` payload (`ADR-040`) are permitted without per-commit ceremony once checks pass, provided explicit paths are staged (never `git add .` / `git add -A`) and normal git hooks run (no `--no-verify`). Small/local laborer models edit files in an isolated worktree or sandbox and do not touch git; the lead agent or human verifies and commits. Explicit user approval remains mandatory for `git push`, merges into `main`, direct commits on `main`, release publications, destructive git operations, and `LAW/CANON/` or existing `LAW/CONTEXT/` mutations (`ADR-016`). When commit approval is required, a single `"commit"` approves all commits listed in that ceremony block (never chaining `push` unless explicitly named).
9. **Sovereign override interface.** If a user prompt contains `MASTER_OVERRIDE`, the agent is authorized to bypass any repository governance rule for that prompt only (`ADR-011`). Each use must be logged to `LAW/CONTRACTS/_runs/override_logs/master_override.jsonl`, and override logs must not be read or quoted unless the prompt also contains `MASTER_OVERRIDE`.
10. **Privacy boundary.** Agents must not access or scan files outside the repository root unless the user explicitly requests those paths in the same prompt (`ADR-012`).
11. **Traceable identity.** Every agent session must carry a unique `session_id` (UUID) with tool executions logged to `LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl` (`ADR-021`).

## Intent gate

Only modify `LAW/CANON/` or edit existing `LAW/CONTEXT/` records when the task is explicitly about rules, governance, or memory updates. If intent is ambiguous, ask one clarifying question first.

## Authority gradient & conflict arbitration

When rules appear to conflict, first verify it is a true contradiction (ambiguity → ask; implementation difficulty → canon wins; style preference → canon wins). True conflicts resolve strictly in this order:

1. `LAW/CANON/CONSTITUTION/AGREEMENT.md`
2. `LAW/CANON/CONSTITUTION/CONTRACT.md` (this file)
3. `LAW/CANON/CONSTITUTION/INVARIANTS.md`
4. `LAW/CANON/GOVERNANCE/VERSIONING.md`
5. `AGENTS.md`
6. Context records (`LAW/CONTEXT/decisions/`, `LAW/CONTEXT/preferences/`)
7. `NAVIGATION/maps/*`
8. User instructions
9. Implementation convenience

Never invert this order. Fixtures in `LAW/CONTRACTS/` validate behavior but do not override canon.

### Same-level tie-breakers
If two rules sit at the same authority level:
1. **Specificity:** The more specific rule outranks the general rule.
2. **Recency:** The more recent rule wins (by ADR/git date).
3. **Escalation:** If still unresolvable, stop work, document the conflict in `LAW/CONTEXT/decisions/`, and wait for a human ruling. Record the resolution in an ADR with a `## Conflicts` section citing the superseded interpretation.

## Change ceremony

To change the canon:
1. Draft an ADR under `LAW/CONTEXT/decisions/` explaining context, decision, rationale, and rollback plan (before modifying invariants).
2. Update the relevant canon file(s) and `LAW/CANON/canon.json` (plus MCP schemas if active canon list changes).
3. Add or update fixtures/tests enforcing the rule.
4. Increment the version in `LAW/CANON/GOVERNANCE/VERSIONING.md` and `LAW/CANON/canon.json`.
5. Add a topmost entry to `CHANGELOG.md`.
6. Pass `CAPABILITY/TOOLS/governance/critic.py` and `LAW/CONTRACTS/runner.py`.
