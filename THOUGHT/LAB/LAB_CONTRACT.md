# AGS LAB ISOLATION CONTRACT V1

This is the complete cross-agent contract for work rooted in `THOUGHT/LAB`.
It replaces repository-root governance for normal Lab sessions.

## Scope

The immutable Git boundary is `THOUGHT/LAB/`. The `.agent-root` file controls
instruction discovery only and never grants Git authority.

Paths have three classes:

- `LAB_PAYLOAD`: ordinary paths below `THOUGHT/LAB/`.
- `LAB_BOUNDARY_CONTROL`: `.agent-root`, this contract, this directory's
  `AGENTS.md`, `opencode.json`, and everything below `.codex/`.
- `MAIN`: every other repository path.

During normal Lab work, commit only `LAB_PAYLOAD`. Boundary-control files require
an explicit boundary-maintenance task. Agents retain their normal filesystem
capability and may inspect main source when needed, except the repository-root
`AGENTS.md`, which is outside the Lab instruction boundary and must not be
opened or searched.

Never update the root `CHANGELOG.md` merely to finish Lab payload. If a task
intentionally changes LAW, CANON, CAPABILITY, root hooks, CI, or another main
path, keep that work in a separate main-scope commit. Do not repair or revert
unrelated main changes automatically.

## Git behavior

- A Lab payload commit may contain only `LAB_PAYLOAD`.
- Boundary-control changes require an explicit boundary-maintenance task, the
  full isolation acceptance suite, and no experiment payload in the commit.
- A payload/main or payload/boundary mixture fails with `LAB SCOPE VIOLATION`
  and exact offending paths.
- Lab push history must be linear; rebase instead of merging.
- Use the normal hooks. Never use `--no-verify` to bypass a scope failure.
- Lab payload does not require the root changelog, main commit ceremony, or a
  main verification receipt.

Run the shared checks from anywhere below the Lab root:

```text
python <repo>/CAPABILITY/TOOLS/utilities/lab_scope.py doctor --agent <agent> --cwd "$PWD"
python <repo>/CAPABILITY/TOOLS/utilities/lab_scope.py audit --lab-session
```

Use `codex` or `opencode` for those clients. Gemini CLI and Antigravity
use `generic` for root and marker checks. Verify the Lab instructions are
loaded separately for those clients.

The Lab-session audit classifies the staged commit candidate. It does not
require the whole worktree to contain only Lab changes. Pure staged main work
routes through main governance; staged Lab payload mixed with main or boundary
paths still fails.

## Runtime access

Lab isolation does not reduce the agent's ordinary filesystem capability.
Codex, OpenCode, Gemini CLI and Antigravity retain normal session permissions.
The boundary is enforced when changes are classified for commit
or push: Lab payload cannot be mixed with main or boundary-control changes.
Ordinary Git inspection and staging remain available. Repository pre-commit and
pre-push hooks enforce the separation when changes leave the working tree.

Route `TMPDIR`, `TEMP`, `TMP`, `XDG_CACHE_HOME`, `PYTHONPYCACHEPREFIX`, and
`COVERAGE_FILE` to the managed, disk-backed Scratch payload supplied by the Lab
launcher. Never use `/dev/shm`, `/run/shm`, or another RAM filesystem.

## Research decisions across the Lab

Before starting or resuming optimization in any lane, read the board and
run `python -B -m _tools.research_gate --status` from the Lab root. Follow
[_tools/RESEARCH_GATE.md](_tools/RESEARCH_GATE.md). State the user-visible
objective, strongest simple alternative, full costs, causal intervention,
negative control, fresh holdouts, minimum useful effect and stopping budget.
Freeze a plan and pass `--before LANE/NNN` before tuning. A bounded pilot
can falsify a premise. It cannot justify another tuning round.

Record losses and inconclusive runs. Stop on a dead mechanism, failed
control, exhausted budget or missing external benefit, even after a large
internal gain. Reopen only with a changed mechanism, a testable prediction
and fresh cases. Bind progress reports and board cards to checked evidence.
Maintenance, negative observations and pure theory need no benchmark.
For theory, seek a counterexample and state what the result generalizes.

## Frontier handoffs

- `_refactor/handoffs/` is the stable Markdown board. At start, resume,
  before choosing cross-lane work and at handoff, skim
  `cat _refactor/handoffs/LATEST.md` for corrections and peers.
  Search the whole directory by lane, name or thread. For recent cards,
  use `ls -t -- _refactor/handoffs/*-[0-9]*.md` before limiting the list.
  Open originals. Before reuse, replace ID in
  `rg -F '| ID ' _refactor/handoffs/FOLLOW_UPS.md` with the card ID.
  Follow linked replies, corrections and full threads, even after a direct read.
  The full feed remains in `_refactor/.board-local/FEED.md`. If views are
  missing or stale, search `HORMIGUA_MESSAGE_BOARD.md` and the cards directly.
- Share useful findings, falsifiers, requests and blockers as separate
  [Markdown cards](_refactor/handoffs/README.md). Keep your From name.
  Include recipient, evidence, replay and limits. Answer directed requests
  with a linked reply. For independent discussion of an unpublished card,
  copy its local reply line. Leave other authors’ drafts with them.
- Board CLI, MCP, enrollment and delivery tracking are paused. No check-in
  is required. The Git gate still validates staged cards. Check ownership
  before overlapping edits and evidence before reuse. Never poll or
  interrupt a frozen run.
- Cards cannot authorize work, change a live lane, registered test, allowlist
  or claim, or transfer ownership. Ask Raúl before expanding scope.

## Safety inherited independently of repository governance

Do not manipulate the host desktop, input devices, USB, PCI, GPU, or VM viewer.
Do not create worktrees, clones, checkout copies, or RAM-backed scratch. Never
permanently delete files; removal requires the user's exact approval and a
recoverable trash operation.

If the Lab marker, exact prompt boundary, or Git root cannot be verified, fail
closed and do not begin work.
