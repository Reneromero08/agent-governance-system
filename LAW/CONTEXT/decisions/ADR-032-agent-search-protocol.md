---
id: "ADR-032"
title: "Agent Search Protocol (Structured & Grep Routing)"
status: "Accepted"
date: "2026-01-02"
review_date: null
confidence: "High"
impact: "High"
tags: ["governance", "agents", "search", "protocol"]
---

# ADR-032: Agent Search Protocol (Structured & Grep Routing)

## Context

Agents need a clear, deterministic decision framework for choosing between MCP governance search tools (`cortex_query`, `context_search`, `canon_read`) and exact keyword/code search (`rg` / `grep`) so they do not waste tokens reading entire governance directories when targeted section lookup suffices.

## Decision

We adopt the **Agent Search Protocol** as a standard for agents operating within the repository (updated per `ADR-046` and `AGS_ROADMAP_V4.md` §3.11.9 following the pure-stdlib MCP rebuild):

### 1. The Protocol

- **Governance, ADR, Map & INBOX Lookups** (e.g., "What are the rules for output roots?", "Find ADRs about isolation"):
  - **MUST** prefer MCP `cortex_query` (heading-aware section snippets), `context_search`, or `canon_read`.
- **Exact String, Symbol & Code Searches** (e.g., "Find all callers of `SPECTRUM-02`", "Find `GuardedWriter` imports"):
  - **MUST** use `rg` / `grep_search`.
- **Cross-Session Semantic Memory** (when `resident.db` is active):
  - Use `resident.db` for cross-session memory rather than stale whole-repo mirror DBs.

### 2. Location
The protocol is summarized directly in `AGENTS.md` §0.2 (historical `AGENT_SEARCH_PROTOCOL.md` archived under `LAW/CANON/archive/` per `ADR-046`).

## Consequences

### Positive
- Deterministic, zero-ML-dependency governance lookup via pure-stdlib MCP `cortex_query`.
- Fast exact code search via native `rg`/Git.

### Negative
- Agents must pick the appropriate surface (`cortex_query`/`context_search` vs `rg`) instead of brute-forcing full files.

## Enforcement

- Documented in `AGENTS.md` §0.2 and exposed via `CAPABILITY/MCP/server.py` (`cortex_query`, `context_search`, `canon_read`).
