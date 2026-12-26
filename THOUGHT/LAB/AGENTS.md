# AGS LAB ISOLATION CONTRACT V1

This is the compact Lab contract for Codex, Gemini CLI and Antigravity.
OpenCode loads `LAB_CONTRACT.md`.

- The immutable Git boundary is `THOUGHT/LAB/`; `.agent-root` controls only
  instruction discovery and grants no Git authority.
- Normal Lab commits contain only experiment payload below `THOUGHT/LAB/`.
- `.agent-root`, this file, `LAB_CONTRACT.md`, `opencode.json`, and `.codex/**`
  are boundary controls and are read-only outside an explicit
  boundary-maintenance task.
- Every path outside `THOUGHT/LAB/` is main scope. Agents retain their normal
  filesystem capability, but a Lab task must not turn an incidental main edit
  into part of its Lab commit. Do not open or search the repository-root
  `AGENTS.md`, and do not update the root `CHANGELOG.md` merely for Lab payload.
- A Lab payload commit contains only payload. Payload mixed with main or
  boundary paths fails with `LAB SCOPE VIOLATION` and exact paths. Boundary
  controls never share a commit with experiment payload.
- Use the normal Git hooks. Never bypass a scope failure with `--no-verify`.
  Lab payload needs no root changelog, main ceremony, or main push receipt.
- Lab push history is linear; rebase instead of merging.
- All four clients retain their normal file and Git access. Repository hooks
  audit commit and push scope; they do not pretend that out-of-Lab files are
  inaccessible.
- Route caches and temporary output to launcher-provided managed disk-backed
  Scratch. Never use `/dev/shm`, `/run/shm`, or other RAM-backed scratch.
- Do not manipulate VM viewers, the desktop, input, USB, PCI, or GPU. Do not
  create worktrees, clones, or checkout copies. Never permanently delete;
  removal requires exact user approval and recoverable trash.
- If project root, prompt input, marker, or Git root cannot be verified, fail
  closed and do not begin work.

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

Deeper `AGENTS.md` files may add experiment-specific directions but cannot
widen this boundary. Run `lab_scope.py doctor` and `audit --lab-session` as
documented in `LAB_CONTRACT.md` before consequential Git operations. The audit
checks the staged commit candidate; unrelated unstaged work does not block it.
