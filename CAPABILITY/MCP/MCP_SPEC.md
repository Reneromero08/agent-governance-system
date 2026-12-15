# AGS MCP Server Specification

**Version:** 0.3.0
**Protocol:** Model Context Protocol (MCP) — JSON-RPC 2.0 over stdio (`2024-11-05` / `2025-03-26`)
**Entrypoint:** `LAW/CONTRACTS/ags_mcp_entrypoint.py` (also runnable via `python -m CAPABILITY.MCP.server` or `python CAPABILITY/MCP/server.py`)

---

## 1. Design Principles

1. **Local execution.** The server needs no database service or model at startup. Each Lab call sends a single JSON request on stdin to a fixed, single-use Python worker. Only the worker imports the Lab API. Only explicit semantic discovery invokes the offline model. Two registered controls use NumPy. Server standard output carries JSON-RPC only.
2. **Fail-closed security:** `canon_read` enforces `[A-Z0-9_-]+` + `is_path_under_root`; `context_search` allowlists `decisions|preferences|rejected|open`; `skill_run` blocks `_TEMPLATE`/`_*`, writes only under `LAW/CONTRACTS/_runs/_tmp/`, and enforces bounded timeouts (`1-300s`).
3. **ADR-021 observability:** Every session mints a UUID exposed via `session_info` and logged with file locking to `LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl`.
4. **Protocol compliance:** Auto-detects `Content-Length` framed mode or JSONL mode, enforces `MAX_FRAME_BYTES` (`10 MiB`), supports `ping` and `resources/templates/list`, and returns proper JSON-RPC 2.0 error responses in both transport modes.

---

## 2. Tools

| Tool | Required Args | Optional Args | Governed |
|---|---|---|---|
| `canon_read` | `file` (stem from `LAW/CANON/canon.json`) | — | Read-only |
| `context_search` | — | `type`, `query`, `status`, `tags`, `limit` | Read-only |
| `context_review` | — | `days` (`0-3650`, default `30`) | Read-only |
| `cortex_query` | `query` | `scope` (`all\|canon\|context\|maps\|inbox`), `limit` | Read-only (cached, heading-aware) |
| `governance_check` | — | `include_canon_js` (default `true`) | Read-only (preflight) |
| `skill_discovery` | — | `query`, `limit` | Read-only |
| `skill_run` | `skill`, `input` | `timeout` (`1-300`, default `60`) | `@governed_tool` + `GuardedWriter` |
| `session_info` | — | `identity_only`, `include_audit_log`, `limit` | Read-only. Compact identity takes precedence over logs. |
| `board_checkpoint` | `lanes` (specific first) | `all`, `ack` | Read-only preview. Exact-page acknowledgment requires a bound ID and passes the mutation gate. |
| `board_discover` | `query` | `lanes`, `semantic`, `related`, `all` | Read-only. Word overlap by default. |
| `board_evidence` | `id` | `expand` array of `card`, `related`, `impact`, `verify` | Read-only. Only registered controls or pinned artifacts can yield a verification receipt. |
| `board_tasks` | — | `action`, `lanes`, `id`, `claim`, `minutes` | Read-only list. Reservations use the bound reader and pass the mutation gate. |

Board tools return one JSON-encoded text block. Only a launcher with an
enrolled `AGS_AGENT_ID` can view or acknowledge its personal page, take a
task by card ID, or extend or drop its own claim by number. Public reads
operate on this checkout, including local drafts. Acknowledgments and claims
share the CLI's SQLite transactions. Notifications cannot mutate board
state. Audit entries omit board arguments and results. See the
[board protocol](README.md#lab-board-tools).

---

## 3. Resources

| URI | Source | MIME Type |
|---|---|---|
| `ags://canon/agreement` | `LAW/CANON/CONSTITUTION/AGREEMENT.md` | `text/markdown` |
| `ags://canon/contract` | `LAW/CANON/CONSTITUTION/CONTRACT.md` | `text/markdown` |
| `ags://canon/invariants` | `LAW/CANON/CONSTITUTION/INVARIANTS.md` | `text/markdown` |
| `ags://canon/versioning` | `LAW/CANON/GOVERNANCE/VERSIONING.md` | `text/markdown` |
| `ags://canon/crisis` | `LAW/CANON/GOVERNANCE/CRISIS.md` | `text/markdown` |
| `ags://canon/stewardship` | `LAW/CANON/GOVERNANCE/STEWARDSHIP.md` | `text/markdown` |
| `ags://canon/verification` | `LAW/CANON/GOVERNANCE/VERIFICATION_PROTOCOL_CANON.md` | `text/markdown` |
| `ags://context/decisions` | `LAW/CONTEXT/decisions/*.md` | `application/json` |
| `ags://context/preferences` | `LAW/CONTEXT/preferences/*.md` | `application/json` |
| `ags://context/rejected` | `LAW/CONTEXT/rejected/*.md` | `application/json` |
| `ags://context/open` | `LAW/CONTEXT/open/*.md` | `application/json` |
| `ags://maps/entrypoints` | `NAVIGATION/maps/ENTRYPOINTS.md` | `text/markdown` |
| `ags://agents` | `AGENTS.md` | `text/markdown` |

---

## 4. Module Layout (`CAPABILITY/MCP/`)

```text
CAPABILITY/MCP/
├── __init__.py
├── server.py                      # AGSMCPServer, tool dispatch and JSON-RPC 2.0 stdio loop
├── protocol.py                    # Framed + JSONL stdio transport (10 MiB frame cap)
├── primitives.py                  # clamp_limit, MAX_RESULTS_PER_PAGE
├── validation.py                  # Canonical CMP-01 path validation (shared with skill_runtime.py)
├── selftest.py                    # Fail-closed --test self-test covering all tools/resources/prompts
├── verify_governance.py           # CI & local-gate drift/security smoke verifier
├── claude_desktop_config.json     # Client setup template
├── README.md                      # Quick start & tool reference (CI-checked by verify_governance.py)
├── MCP_SPEC.md                    # This specification
└── schemas/
    ├── tools.json                 # Tool input schemas (CI-checked against server.tool_handlers)
    ├── resources.json             # Resource URI catalog (CI-checked for readability)
    └── governance/
        ├── adr.schema.json        # ADR frontmatter schema (enforced by critic.py)
        ├── skill.schema.json      # SKILL.md frontmatter schema (enforced by critic.py)
        └── style.schema.json      # STYLE frontmatter schema (enforced by critic.py)
```
