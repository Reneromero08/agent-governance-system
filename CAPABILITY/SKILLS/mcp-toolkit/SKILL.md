---
name: mcp-toolkit
description: "Toolkit for AGS MCP (Model Context Protocol) operations: access validation, client extension verification, smoke testing, and pre-commit MCP health checks."
disable-model-invocation: true
---
**required_canon_version:** >=3.0.0

# Skill: mcp-toolkit

**Version:** 2.0.0

**Status:** Active

## Purpose

Toolkit for AGS MCP operations: detecting raw filesystem/DB token waste, verifying MCP client entrypoints, running MCP governance smoke checks, and performing pre-commit MCP checks.

## Operations

| Operation | Description |
|-----------|-------------|
| `validate_access` | Validate agent uses live MCP tools (`cortex_query`, `canon_read`, `context_search`, `skill_discovery`, `session_info`) vs manual raw operations |
| `verify_extension` | Verify `LAW/CONTRACTS/ags_mcp_entrypoint.py` self-test and `CAPABILITY/MCP/verify_governance.py` |
| `smoke` | Run live MCP entrypoint self-test and governance smoke checks |
| `precommit` | Pre-commit MCP health checks (supports `dry_run: true`) |

## Inputs

`input.json` fields:

- `operation` (string, required): `validate_access`, `verify_extension`, `smoke`, or `precommit`
- `validate_access`: `agent_action`, `agent_code_snippet`, `files_accessed`, `databases_queried`
- `verify_extension` / `smoke`: `client`, `entrypoint_substring`, `args`
- `precommit`: `entrypoint`, `args`, `dry_run`

## Constraints

- Must not modify `LAW/CANON/` or `LAW/CONTEXT/`
- Writes only under allowed roots via `GuardedWriter`
- Stdio-only MCP server (no background daemon PID or Windows bridges per ADR-042)

## Fixtures

- `fixtures/basic/` — `validate_access` fixture verified by `LAW/CONTRACTS/runner.py`
