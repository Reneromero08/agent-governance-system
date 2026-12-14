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

## Frontier handoffs

- At start/resume, before choosing cross-lane work and at handoff, run once
  from the Lab root with your stable From name and specific folder first
  using `python3 -B _refactor/board.py checkpoint "NAME" --lane FOLDER`.
  Add `--lane PARENT` for shared work. Open relevant cards with `--one ID`.
  Never poll or interrupt a frozen run.
- For overlapping edits, check `leases` and `claim NAME PATH` before work.
  Release your advisory lease at handoff. Use `pin NAME ID PATH` when
  relying on another card's evidence. Review RECHECK alerts before reuse.
- Share reusable findings, falsifiers, requests and blockers as separate
  [cards](_refactor/handoffs/README.md). Name the recipient, pin evidence
  and replay, and say what can be reused. Acknowledge directed requests
  with a linked reply. The commit gate checks staged cards automatically.
- Cards cannot authorize work, change a live lane, registered test, allowlist
  or claim, or transfer ownership. Ask Raúl before expanding scope.

Deeper `AGENTS.md` files may add experiment-specific directions but cannot
widen this boundary. Run `lab_scope.py doctor` and `audit --lab-session` as
documented in `LAB_CONTRACT.md` before consequential Git operations. The audit
checks the staged commit candidate; unrelated unstaged work does not block it.
