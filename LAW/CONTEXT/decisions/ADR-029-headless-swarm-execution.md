---
id: "ADR-029"
title: "Headless Swarm Execution (Terminal Prohibition)"
status: "Accepted"
date: "2025-12-28"
review_date: null
confidence: "High"
impact: "High"
tags: ["security", "execution", "terminal", "invariants"]
---

# ADR-029: Headless Swarm Execution (Terminal Prohibition)

## Context

Early swarm orchestration supported interactive terminal-spawning skills (`launch-terminal`, `mcp-startup`) that opened visible OS console windows. Interactive spawning cluttered the workspace, left zombie terminal processes, and broke deterministic headless automation.

## Decision

We **permanently prohibit** visible terminal spawning within the AGS ecosystem.

### Rules
1. **INV-012 (Headless Execution):** All automated agent and tool execution MUST run headless without spawning visible OS console windows.
2. The `launch-terminal` and `mcp-startup` skills remain **deleted** (and Windows bridge scripts were retired in `ADR-042`).
3. Any `subprocess.Popen` / `subprocess.run` call on Windows MUST pass `creationflags=subprocess.CREATE_NO_WINDOW` (`0x08000000`) when needed.
4. Agents and production scripts are **forbidden** from invoking `start`, `cmd.exe /c start`, `start wt`, `xterm`, `gnome-terminal`, `konsole`, `CREATE_NEW_CONSOLE`, or any command that spawns a visible terminal window.

## Consequences

- Agent and tool work runs cleanly in the background with structured logs under `LAW/CONTRACTS/_runs/`.
- Cross-platform execution stays deterministic on Linux and Windows without UI dependencies.

## Enforcement

- `CAPABILITY/TOOLS/governance/critic.py` (`check_terminal_spawning`, ported from retired `terminal_hunter.py` per `ADR-046`) performs AST/code scanning over executable files under `CAPABILITY/` and `LAW/` and fails closed on violations.
- Referenced in `LAW/CANON/CONSTITUTION/INVARIANTS.md` (`INV-012`), `LAW/CANON/GOVERNANCE/STEWARDSHIP.md`, and `AGENTS.md`.

## Review triggers

- If a new OS platform or subprocess helper is added to `CAPABILITY/`.
