---
id: "ADR-004"
title: "Model Context Protocol (MCP) Integration"
status: "Accepted"
date: "2025-12-21"
confidence: "High"
impact: "High"
tags: ["integration", "protocol", "architecture"]
---

<!-- CONTENT_HASH: d78acd68d89c63dddd6dd73aee7a8672336f93df475b504c602e5310d04dd8c8 -->

# ADR-004: Model Context Protocol (MCP) Integration

**Deciders:** Antigravity (Agent), User

## Context

The Agent Governance System (AGS) needs a standardized way to expose its governance tools (`canon_read`, `context_search`, `context_review`, `cortex_query`, `governance_check`, `skill_discovery`, `skill_run`, `session_info`) to external LLM clients (like Claude Desktop or IDE extensions) without rewriting custom glue code for every client.

## Decision

We will implement the **Model Context Protocol (MCP)** specification.

1.  **Transport**: We will use `stdio` (Standard Input/Output) as the transport layer. This is the simplest and most robust method for local desktop integration.
2.  **Server Location**: The implementation resides in `CAPABILITY/MCP/server.py` (pure-stdlib, zero external DB/ML dependencies) and `CAPABILITY/MCP/schemas/`.
    - The recommended runtime entrypoint is `LAW/CONTRACTS/ags_mcp_entrypoint.py` to keep audit logs under allowed output roots.
3.  **Governance Integration**: Expose read-only governance inspection (`canon_read`, `context_search`, `context_review`, `cortex_query`, `governance_check`, `skill_discovery`, `session_info`) and validated skill execution (`skill_run`) with MCP tool annotations and JSON Schema Draft-7 argument validation.
4.  **Verification**: MCP readiness is verified via `CAPABILITY/MCP/verify_governance.py`, `LAW/CONTRACTS/ags_mcp_entrypoint.py --test`, and `CAPABILITY/SKILLS/mcp-toolkit/` (`smoke`, `verify_extension`).

## Alternatives considered

- **REST API (FastAPI)**:
    - *Pros*: Standard HTTP tech.
    - *Cons*: Requires port management, firewall rules, and more complex auth for local desktop use.
- **Custom CLI JSON Interface**:
    - *Pros*: We already partially have this.
    - *Cons*: Not interoperable with standard AI clients.

## Rationale

MCP is emerging as the standard for connecting AI models to local context. Adopting it aligns AGS with the broader ecosystem and allows "Code-Less" integration with any MCP-compliant client.

## Consequences

- **Dependency**: We implicitly depend on the stability of the MCP spec.
- **Security**: All MCP tools enforce `.quarantine` fail-closed checks, Draft-7 input validation, path-traversal allowlists, and `GuardedWriter` / CMP-01 write boundaries (`CAPABILITY/MCP/validation.py`).
- **Audit Logs**: MCP audit logs are written to `LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl` tagged with `session_id` (ADR-021).

## Enforcement

- All external tools must be declared in `CAPABILITY/MCP/schemas/tools.json`.
- `CAPABILITY/MCP/server.py` is the reference implementation.
- MCP verification runs via `CAPABILITY/MCP/verify_governance.py`, `CAPABILITY/MCP/selftest.py`, and `CAPABILITY/SKILLS/mcp-toolkit/`.
