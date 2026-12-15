---
name: delegate
description: Use for /delegate, $delegate, or an explicit request to delegate through OpenCode Go. The main agent chooses how to divide the work and verifies the result.
metadata:
  opencode/autoinvoke: false
---

# /delegate

**Version:** 1.3.0

**Status:** Active

**required_canon_version:** >=3.0.0

You are the main coordinating agent in the user's current conversation. A bare `/delegate` delegates the active task. Choose the mode, roles and evidence appropriate to that task without asking the user to pick a workflow. Honor the user's explicit choices. Keep responsibility for scope, review, release and the final answer.

| Choose | When | Who does the work |
| --- | --- | --- |
| **Directed** | A sensitive decision, tightly specified deliverable or review using selected excerpts. Prefer this when repository access is unnecessary. | You frame the questions, reconcile findings, choose the design, apply authorized changes and run checks. Flash supplies evidence and proposed patches. |
| [**Complementary**](references/complementary.md) | The user asks for a Compass swarm or different observations could reveal something each worker would miss alone. | You choose the questions and decide what each worker sees. Independent text-only workers return evidence for you to combine and check. |
| **Managed** | The user wants you to supervise, wants one OpenCode session, or wants Flash to investigate, implement and test. | One Flash lead chooses tactics and can propose the next graph-backed cleanup. You approve scope, inspect evidence and return corrections to that lead. |

State the choice briefly. When the user says supervision only, delegate investigation, edits, tests and corrections. Personally inspect the diff and actual results. Never silently take over implementation, change modes on failure or create a replacement session to escape a blocker.

## Shared rules

- This skill works for any supported coordinating agent (Codex, Antigravity, Gemini CLI, etc.). Use the bundled [dispatcher](scripts/dispatch.py) and **`opencode-go/deepseek-v4.1-flash`** for all workers, helpers and retries. Never forward the slash command, substitute a provider alias, or bypass the dispatcher with another coordinator. Report any failed route check.
- Use the assigned checkout, working directory and applicable AGS rules. Check active ownership before edits. Never delegate destructive actions, extra worktrees or clones, RAM scratch, desktop, device or VM operations. Keep secrets, unrelated user data and held-out answers out of prompts.
- Start from the assigned directory. Inside a Codex turn, use launcher-managed disk Scratch in `AGS_LAB_SCRATCH` or pass `--scratch` with the exact payload from `codex-scratch allocate delegate --kind temp --reason "OpenCode Go delegation receipts"` and close out allocations under the usual Scratch rules. For non-Codex coordinators (Antigravity, Gemini CLI, etc.), pass a disk-backed `--scratch` / `AGS_LAB_SCRATCH` directory (never `/tmp` `tmpfs`, `/dev/shm`, or `/run/shm`) or omit `--scratch` to use the gitignored disk-backed `LAW/CONTRACTS/_runs/_tmp/delegate` root. Keep the same directory and payload for a task. Keep recovery records separate from disposable logs.

```bash
dispatch="$(git rev-parse --show-toplevel)/CAPABILITY/SKILLS/agents/delegate/scripts/dispatch.py"
```

## Directed

1. Frame the task and send distinct factual questions together. Supply only relevant excerpts and source locations. Workers have no file access or shell. Explorers cannot delegate.
2. Read all reports, verify the cited evidence yourself, resolve conflicts and tell the user your conclusion. Write your own synthesis and acceptance criteria.
3. Send concrete assignments to Flash. Split independent work and sequence dependent work. Work agents may use direct text-only Flash helpers. Review each proposal and personally integrate and verify authorized edits. Never execute generated shell text blindly.

```bash
python3 -B "$dispatch" explore <<'JSON'
{"goal":"Fix duplicate imports","context":"Selected code with locations","jobs":["Trace import insertion.","Identify missing regression cases."]}
JSON
python3 -B "$dispatch" work <<'JSON'
{"receipt":"EXPLORATION_RECEIPT","synthesis":"I verified the alias collision. Preserve aliases and first-seen order.","context":"Reviewed source and test interfaces","jobs":["Return a minimal patch.","Return regression tests."]}
JSON
```

## Managed

Use [the managed request examples](references/managed.md) for the exact fields. Keep one lead per task. Only the lead may start helpers, as many as useful, at most one level deep. Helpers work from relevant excerpts and cannot use tools or delegate. No mandatory fan-out.

1. **Discover read-only.** Ask for a ranked, evidenced candidate, affected consumers, exact paths and a check that would disprove the finding. For cross-project work start with a compact graph query. Confirm the relevant code and current ownership. A graph edge is a lead. Archived inputs, historical experiments and active lanes require particular care.
2. **Authorize narrowly.** Resume with the latest receipt, reviewed file hashes and exact commands. Preserve live files, readers versus writers, fallback behavior and unrelated work. For a bug ask for the original failure, then passing regression and related checks. Send corrections to this same lead with fresh grants.
3. **Review independently.** Inspect all changed hunks, test outputs and exit codes. Check negative cases and unintended consumers. Record material corrections, rejected proposals, scope drift and independent successes in the next review field. Use evidence over multiple tasks to expand responsibility. Keep a short handoff of decisions, paths and unresolved risks when context grows. Avoid repeated failed queries, broad dumps and restarting exploration.
4. **Finish within authority.** If a local commit is authorized and review passes, use the dispatcher's separate `commit` step for the exact tested hashes. Never give the model unrestricted Git access. No automatic push. If blocked, preserve the work and report what remains.

Report actual model, session reuse, helper count, changes, test evidence, material interventions and commit state concisely. Distinguish proposals from executed work.
