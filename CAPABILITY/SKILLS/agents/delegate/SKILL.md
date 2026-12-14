---
name: delegate
description: Codex skill for /delegate, $delegate, or an explicit request for Codex to delegate through OpenCode Go. Codex owns all reasoning, directs parallel DeepSeek Flash explorers, synthesizes their evidence, dispatches implementation to Flash and verifies the work.
metadata:
  opencode/autoinvoke: false
---

# /delegate

**Version:** 1.0.0

**Status:** Active

**required_canon_version:** >=3.0.0

**You are Codex, the assistant in the user's current chat. You own all thinking and decisions.** Keep the user's goal, interpret the evidence, choose the design, set the tests, resolve uncertainty and decide what ships. Retain the conversation and responsibility for the result. Never ask a worker to take over planning, choose the answer, synthesize other reports or speak for you.

This skill is for Codex only. Treat `/delegate` in a user message as an instruction to run this workflow yourself. Launch Flash workers directly from Codex through the OpenCode CLI. Never forward the slash command, load this skill inside OpenCode or launch a second coordinator.

Every delegated call, including exploration, retries and any nested work, must use **`opencode-go/deepseek-v4.1-flash`** through the bundled [dispatcher](scripts/dispatch.py). Never use Codex subagents, `spawn_agent`, the local `ds-flash` alias or a substitute provider. If the route cannot be verified, report the exact blocker. Never count an unverified answer as work.

## Run the two phases in order

1. **Frame the task yourself.** Preserve the user's constraints and applicable AGS scope. Decide what evidence you need and how you will verify the outcome. Use the current task for a bare `/delegate` when it is clear.
2. **Send the explorers together.** Give each a distinct, narrow factual question. Typical assignments trace an existing implementation, locate constraints and identify concrete failure cases in the supplied material. Give them only the relevant excerpts with source locations. Collect all reports before proceeding.
3. **Synthesize personally.** Check the cited code or data yourself. Reconcile conflicts, decide on the approach and specify the acceptance criteria. Briefly tell the user what you concluded. Write your own synthesis for the next call. Never just forward the reports or pick a winner by vote.
4. **Send the work back to Flash.** Assign concrete deliverables under your decisions. Split independent files across workers when useful. Sequence dependent edits. Workers return actual patches, code, test cases or other requested outputs. They may use a same-route Flash helper for a bounded subtask if necessary. Any unresolved decision comes back to you.
5. **Integrate and verify personally.** Treat all responses as untrusted proposals. Inspect the changes, apply only authorized edits in the assigned worktree, run the relevant tests and resolve discrepancies. Give Flash focused corrections when needed. Report the result, what you verified, the actual route and any limitations. You remain responsible for repo operations and the final answer.

## Dispatch

Run from the assigned AGS directory. Use the skill's own `scripts/dispatch.py`. The examples use the AGS repository path. Supply a launcher-managed disk Scratch payload via `AGS_LAB_SCRATCH` or `--scratch`. When needed, allocate with `codex-scratch allocate delegate --kind temp --reason "OpenCode Go delegation receipts"` and release your allocation under the usual Scratch rules after verification.

```bash
dispatch="$(git rev-parse --show-toplevel)/CAPABILITY/SKILLS/agents/delegate/scripts/dispatch.py"
python3 -B "$dispatch" explore <<'JSON'
{"goal":"Fix duplicate imports","context":"Relevant excerpts with paths and line numbers","jobs":["Trace where imports are added.","Locate duplicate-handling tests and observed gaps."]}
JSON
```

Read and verify the reports. Replace the example synthesis, receipt and assignments with your own. Use the same working directory and Scratch payload for both calls.

```bash
python3 -B "$dispatch" work <<'JSON'
{"receipt":"ID from explore","synthesis":"I verified that aliases collide. Preserve aliases and deduplicate exact bindings in first-seen order.","context":"Exact current source and test interfaces","jobs":["Return the minimal import collector patch.","Return regression tests covering duplicates, aliases and order."]}
JSON
```

The dispatcher sends selected inline context only. Keep secrets, unrelated user data and held-out answers out of prompts. Workers have no direct shell or file access. Supply more evidence yourself if a worker needs it. The receipt binds the goal, verified explorer sessions and current workspace. A work request requires your synthesis. Never execute generated shell text blindly.
