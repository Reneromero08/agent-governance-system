---
id: "ADR-042"
title: "Retire Windows-Only Bridge Skills and Scripts"
status: "Accepted"
date: "2026-12-03"
confidence: "High"
impact: "Low"
tags: ["governance", "skills", "mcp", "retirement", "windows"]
---

# ADR-042: Retire Windows-Only Bridge Skills and Scripts

## Context

`CAPABILITY/SKILLS/utilities/powershell-bridge/`, `CAPABILITY/SKILLS/utilities/terminal-bridge/`, `CAPABILITY/MCP/powershell_bridge.ps1`, `CAPABILITY/MCP/powershell_bridge_config.json`, and `CAPABILITY/MCP/start_simple.cmd` were built as Windows-specific workarounds for early agent command execution and foreground MCP launching. Modern agent runtimes execute natively on Linux without requiring a local PowerShell HTTP bridge or `.cmd` wrapper.

## Decision

1. **Remove active Windows-only skills and scripts:** Remove `CAPABILITY/SKILLS/utilities/powershell-bridge/`, `CAPABILITY/SKILLS/utilities/terminal-bridge/`, `CAPABILITY/MCP/powershell_bridge.ps1`, `CAPABILITY/MCP/powershell_bridge_config.json`, and `CAPABILITY/MCP/start_simple.cmd` (preserved in Git history).
2. **Update MCP docs and `mcp-toolkit`:** Update `CAPABILITY/MCP/{MCP_SPEC,QUICKSTART,README}.md` to use direct Python entrypoints (`python LAW/CONTRACTS/ags_mcp_entrypoint.py`), and update `CAPABILITY/SKILLS/mcp-toolkit/` to use native OS PID inspection (`os.kill(pid, 0)` on POSIX) instead of PowerShell bridge fallbacks.
3. **Preserve historical records:** Existing release proofs (`NAVIGATION/PROOFS/`) and prior ADRs remain untouched.

## Consequences

- Eliminates unused Windows-only skills, fixtures, and PowerShell bridge configuration.
- Fixes `mcp-toolkit` PID checking on Linux to work natively without PowerShell.

> **Follow-up (2026-12-04, `7e5477ce`):** `CAPABILITY/MCP/QUICKSTART.md` and daemon PID-check logic in `mcp-toolkit` were subsequently removed during the pure-stdlib MCP cleanup.
