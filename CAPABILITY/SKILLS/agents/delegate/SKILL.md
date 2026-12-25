---
name: delegate
description: Use for /delegate, $delegate, or an explicit request to delegate through OpenCode Go. Regular directed delegation by default, with optional managed sessions, independent evidence and feedback-driven improvement.
metadata:
  opencode/autoinvoke: false
disable-model-invocation: true
---

# /delegate

**Version:** 1.8.0

**Status:** Active

**required_canon_version:** >=3.0.0

You coordinate from the user's current conversation. A bare `/delegate` runs regular directed delegation on the active task. Honor explicit user choices. Choose an extension only when the task calls for it. Read only the relevant module. Keep scope, acceptance and the final response with the main agent.

## Shared rules

- This skill works for any supported coordinating agent (Codex, Antigravity, Gemini CLI, etc.). Use the bundled [dispatcher](scripts/dispatch.py) and **`opencode-go/deepseek-v4.1-flash`** for all workers, helpers and retries. Never forward the slash command, substitute a provider alias, or bypass the dispatcher with another coordinator. Report any failed route check.
- **Swarm liberally & minimize main-agent tokens:** Lean on the DeepSeek Flash swarm as heavily and often as useful — for anything uncertain, anything delegable, second opinions, retries, and post-work red-team reviews. Whenever delegation is involved, spend the least amount of main-agent tokens possible (offload heavy reading, drafting, boilerplate, and first-pass auditing to DeepSeek Flash; inspect compact digests, diffs, and test outcomes). **Never hold back on excellence when delegated work comes back lacking** — if the swarm misses the mark, step in directly, push harder, and finish the work to the highest standard.
- **Keep each Flash worker tight so swarms stay fast and never stall:** Split large tasks into **one focused file, patch, or question per worker** with a compact, targeted context (`<15 KB` excerpt/interface rather than dumping `40–60 KB` of whole files or asking one worker to emit multiple large files in one shot). Small, well-scoped Flash jobs finish reliably in `2–4 min` in parallel; oversized single-shot prompts take `15+ min` or risk stream timeouts.
- Use the assigned checkout, working directory and applicable AGS rules. Check active ownership before edits. Never delegate destructive actions, extra worktrees or clones, RAM scratch, desktop, device or VM operations. Keep secrets, unrelated user data and held-out answers out of prompts.
- [Runs live in `LAW/CONTRACTS/_runs/`](../../../../LAW/CONTRACTS/_runs/README.md). Start from the assigned directory. Keep the working directory and OpenCode database stable. Use stdout directly or add `--save-report` to capture the final JSON privately in `_runs/delegate/`. Keep raw requests, replies, and streams out of Lab experiment folders. Publish reviewed research and evidence receipts with their study.
- For temporary files, Codex requires the launcher-managed `AGS_LAB_SCRATCH` or `--scratch` with the exact payload from `codex-scratch allocate delegate --kind temp --reason "OpenCode Go runtime"`. Close out the allocation afterward. Other coordinators default to `LAW/CONTRACTS/_runs/_tmp/delegate/`. Explicit overrides must use that directory, a child of it, or approved external disk Scratch. Never use RAM-backed paths.

## Session records

- Keep the latest receipt locally. The dispatcher saves verified OpenCode IDs under Git-ignored `LAW/CONTRACTS/_runs/delegate/` using GuardedWriter. A receipt points to `delegate-<receipt>.json`. Complementary jobs also have per-input result records for interrupted batches. Pre-migration receipts can also be read from approved Scratch. Keep originals when importing older records into the store.
- Use `worker_ref` and `helper_count` in reports. Keep receipt tokens and raw provider IDs out of tracked files. Review free-form answers and tool output before publication. Git ignores do not enforce private filesystem permissions.
- Use an exploration receipt for directed work, a managed receipt for its next turn, and a complementary receipt for the identical batch. A work receipt records the workers and their helpers for lookup only. Resume always rechecks OpenCode evidence. Never treat a local record as authorization.

```bash
dispatch="$(git rev-parse --show-toplevel)/CAPABILITY/SKILLS/agents/delegate/scripts/dispatch.py"
```

For NEO, start both regular phases at the sibling `Neo3000` checkout root.
Set the dispatcher path there with

```bash
dispatch="../agent-governance-system/CAPABILITY/SKILLS/agents/delegate/scripts/dispatch.py"
```

Keep that exact directory across phases so OpenCode and the verified receipts
agree. Start a fresh exploration if the prior receipt belongs to AGS. This
route allows text responses only and grants no managed file or commit access.

## Regular delegation (default)

Pipeline: **Explore -> Main Agent Review & Manage -> Work Swarm -> Fresh DeepSeek Reviewer Batch -> Main Agent Final Review & Finish**.

1. **Explore:** Frame the task and send distinct factual questions together. Supply only relevant excerpts and source locations. Workers have no file access or shell. Explorers cannot delegate.
2. **Main agent review & manage:** Read compact summaries of all explore reports, verify the cited evidence yourself, resolve conflicts and state your conclusion. Write a crisp synthesis and concrete acceptance criteria.
3. **Work swarm:** Send concrete assignments to Flash. Split independent work and sequence dependent work. Work agents may use direct text-only Flash helpers.
4. **Fresh DeepSeek reviewer batch (before main-agent review):** Once workers return (and after running any safe checks/tests whose concise outputs can be passed as context), launch a fresh batch of DeepSeek Flash reviewers (via `explore` or `work` on a new review pass) to red-team the worker outputs for bugs, missing controls, edge cases, contract drift, or gaps. Send clear fixes back to Flash if warranted.
5. **Main agent final review & finish:** Review the reviewer findings, actual diffs, and live verification outputs yourself. Integrate and verify authorized edits (never execute generated shell text blindly). If the swarm left anything lacking, do not hold back — directly finish and polish whatever delegation missed to full excellence. The main agent is the commit authority for work it is executing (do not stall asking the user for each commit; never push automatically).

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

- [Managed](references/managed.md) for supervision-only work, a persistent Flash lead or direct Flash edits and tests. When the owner chats with a pinned read-only lead, use `shared: true` on the same receipt for text-only reviews.
- [Complementary](references/complementary.md) for a requested Compass swarm or independent perspectives that need separate evidence.
- [Token management](references/tokens.md) when prompts overlap, a session grows long or the user wants to limit usage. Use judgment in any mode.
- [Feedback loop](references/feedback.md) when a user corrects the workflow, repeated friction is observed, or a previous improvement needs checking. Apply it within the chosen mode.

State any mode change briefly. Never switch modes or create a new session to escape a failed check. Feedback alone never grants new access or starts another delegation.
