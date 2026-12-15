---
name: delegate
description: Use for /delegate, $delegate, or an explicit request to delegate through OpenCode Go. Regular directed delegation by default, with optional managed sessions, independent evidence and feedback-driven improvement.
metadata:
  opencode/autoinvoke: false
---

# /delegate

**Version:** 1.5.0

**Status:** Active

**required_canon_version:** >=3.0.0

You coordinate from the user's current conversation. A bare `/delegate` runs regular directed delegation on the active task. Honor explicit user choices. Choose an extension only when the task calls for it. Read only the relevant module. Keep scope, acceptance and the final response with the main agent.

## Shared rules

- This skill works for any supported coordinating agent (Codex, Antigravity, Gemini CLI, etc.). Use the bundled [dispatcher](scripts/dispatch.py) and **`opencode-go/deepseek-v4.1-flash`** for all workers, helpers and retries. Never forward the slash command, substitute a provider alias, or bypass the dispatcher with another coordinator. Report any failed route check.
- Use the assigned checkout, working directory and applicable AGS rules. Check active ownership before edits. Never delegate destructive actions, extra worktrees or clones, RAM scratch, desktop, device or VM operations. Keep secrets, unrelated user data and held-out answers out of prompts.
- Start from the assigned directory. Inside a Codex turn, use launcher-managed disk Scratch in `AGS_LAB_SCRATCH` or pass `--scratch` with the exact payload from `codex-scratch allocate delegate --kind temp --reason "OpenCode Go delegation receipts"` and close out allocations under the usual Scratch rules. For non-Codex coordinators (Antigravity, Gemini CLI, etc.), pass a disk-backed `--scratch` / `AGS_LAB_SCRATCH` directory (never `/tmp` `tmpfs`, `/dev/shm`, or `/run/shm`) or omit `--scratch` to use the gitignored disk-backed `LAW/CONTRACTS/_runs/_tmp/delegate` root. Keep the same directory and payload for a task. Keep recovery records separate from disposable logs.

```bash
dispatch="$(git rev-parse --show-toplevel)/CAPABILITY/SKILLS/agents/delegate/scripts/dispatch.py"
```

## Regular delegation (default)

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

Report the actual route, what ran, what you verified, material corrections, limitations and commit state. Distinguish proposed work from completed work.

## Optional extensions

- [Managed](references/managed.md) for supervision-only work, a persistent Flash lead or direct Flash edits and tests.
- [Complementary](references/complementary.md) for a requested Compass swarm or independent perspectives that need separate evidence.
- [Token management](references/tokens.md) when prompts overlap, a session grows long or the user wants to limit usage. Use judgment in any mode.
- [Feedback loop](references/feedback.md) when a user corrects the workflow, repeated friction is observed, or a previous improvement needs checking. Apply it within the chosen mode.

State any mode change briefly. Never switch modes or create a new session to escape a failed check. Feedback alone never grants new access or starts another delegation.
