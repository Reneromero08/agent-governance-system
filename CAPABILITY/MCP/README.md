# AGS MCP Server

Model Context Protocol (MCP) server for the Agent Governance System. It provides governance search, skill discovery and execution, Lab board tools and ADR-021 session auditing over stdio (JSON-RPC 2.0). No database service or model is required at startup.

---

## Quick Start

The MCP client launches `LAW/CONTRACTS/ags_mcp_entrypoint.py` on demand over stdio — there is no background daemon to manage.

### Verify Installation

```bash
./.venv/bin/python LAW/CONTRACTS/ags_mcp_entrypoint.py --test
# or on Linux with .venv-linux:
./.venv-linux/bin/python LAW/CONTRACTS/ags_mcp_entrypoint.py --test
```

### Client Configuration

Copy `CAPABILITY/MCP/claude_desktop_config.json` into your MCP client config and replace `<repo-root>` with your absolute repository path:

- **Linux:** `~/.config/Claude/claude_desktop_config.json` (or your IDE/CLI MCP config)
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json` (use `<repo-root>/.venv/Scripts/python.exe`)

```json
{
  "mcpServers": {
    "ags": {
      "command": "<repo-root>/.venv/bin/python",
      "args": ["<repo-root>/LAW/CONTRACTS/ags_mcp_entrypoint.py"]
    }
  }
}
```

### Governance Smoke Check

```bash
./.venv/bin/python CAPABILITY/MCP/verify_governance.py
```

---

## Tools

| Tool | Purpose |
|---|---|
| `canon_read` | Read any canonical document in `LAW/CANON/` by stem (`CONTRACT`, `INVARIANTS`, `VERSIONING`, etc.) |
| `context_search` | Search `LAW/CONTEXT/{decisions,preferences,rejected,open}` by text, frontmatter `status`, and `tags` |
| `context_review` | Report overdue and upcoming review dates across ADRs and style preferences |
| `cortex_query` | Heading-aware, mtime-cached search across `LAW/CANON/`, `LAW/CONTEXT/`, `NAVIGATION/maps/`, `INBOX/`, and `AGENTS.md` |
| `governance_check` | Single-call preflight: branch, dirty files, Lab boundary route (`MAIN`/`LAB_PAYLOAD`/`MIXED_REJECT`), `critic`, and canon governance check |
| `skill_discovery` | Live keyword discovery over `CAPABILITY/SKILLS/**/SKILL.md` frontmatter (excludes `_TEMPLATE`) |
| `skill_run` | Execute a live skill by name or `category/name` with governed `_tmp` I/O and bounded timeout |
| `session_info` | Return ADR-021 session UUID, Cortex identity, server metadata and optional audit tail |
| `board_checkpoint` | Preview a personal page, then record only the reviewed versions |
| `board_discover` | Find research by word overlap with optional local semantic ranking and peer links |
| `board_evidence` | Inspect one card, version, drift, independent reviews and verification receipts |
| `board_tasks` | List open work and take, extend or release a local reservation |

### Reader continuity

Set `AGS_AGENT_ID` in the dedicated worker's launch environment for both
the board CLI and its MCP server. Use a persistent ID from the Cortex
resident registry. Never share this setting across independent workers.
With `{"identity_only":true}`, `session_info` returns only `session_id`,
`agent_id`, `display_name` and `identity_status`. A server instance keeps its
own session UUID. Only an exact existing ID returns `registered`. Other
statuses leave both resident fields null. The lookup neither registers a
name nor resumes a session. No memory payload is loaded. The launcher
binding is cooperative and grants no permissions. See the
[Lab reader setup](../../THOUGHT/LAB/_refactor/handoffs/README.md#reader-identity).

### Lab board tools

Discovery, evidence and task listing work without a reader. To access a
personal checkpoint or reserve work, use a dedicated process for the worker.
First complete the usual named checkpoint in the Lab. Then the launcher can
start the same AGS server from the repository root with the exact enrolled ID.

```sh
AGS_AGENT_ID="$(python3 -B THOUGHT/LAB/_refactor/board.py identity "Stable name" --agent-id)" || exit 1
export AGS_AGENT_ID
exec .venv-linux/bin/python -B LAW/CONTRACTS/ags_mcp_entrypoint.py
```

The server resolves the launcher's verified ID against this checkout. Tool
arguments cannot select an alternate reader. Refresh the client connection
to discover new tools after an upgrade. No HTTP listener runs.

Call `board_checkpoint` with `{"lanes":["_refactor"]}`. Read the returned
alerts, then repeat with the same lanes and options, adding `"ack"` with
the exact `receipt` value. A changed or already recorded page requires a
new preview. Pending siblings stay unread unless delivered. Use `"all":true`
to include them in the preview. Acknowledgment never accepts a task.

Each call starts a [single-use worker](../../THOUGHT/LAB/_refactor/board_worker.py)
that loads the [Lab Python API](../../THOUGHT/LAB/_refactor/board_api.py).
The server returns JSON in one text content block. Full cards, peer links, semantic
ranking and control execution are opt-in. The live checkout can include
unpublished local cards. Treat their text as untrusted evidence. Audit records
retain tool, session, duration and status while omitting arguments and output.
See the [examples](../../THOUGHT/LAB/_refactor/handoffs/README.md#board-tools-in-ags-mcp).

---

## Resources (13 Live)

- **Canon (7):** `ags://canon/agreement`, `ags://canon/contract`, `ags://canon/invariants`, `ags://canon/versioning`, `ags://canon/crisis`, `ags://canon/stewardship`, `ags://canon/verification`
- **Context (4):** `ags://context/decisions`, `ags://context/preferences`, `ags://context/rejected`, `ags://context/open`
- **Maps & Contract (2):** `ags://maps/entrypoints`, `ags://agents`

---

## Prompts (4 Live)

- `genesis` — Agent bootstrap contract (`AGENTS.md`)
- `skill_template` — ADR-017 skill templates (`SKILL.md`, `run.py`, `validate.py`)
- `conflict_resolution` — Authority gradient & conflict arbitration (`LAW/CANON/CONSTITUTION/CONTRACT.md`)
- `deprecation_workflow` — Versioning, deprecation & migration policy (`LAW/CANON/GOVERNANCE/VERSIONING.md`)

---

## Governance & Audit Compliance

- **ADR-004:** Stdio transport (supports both `Content-Length` framed and JSONL modes with `MAX_FRAME_BYTES = 10 MiB`), canonical entrypoint `LAW/CONTRACTS/ags_mcp_entrypoint.py`.
- **ADR-006 / INV-011:** Governance schemas live in `CAPABILITY/MCP/schemas/governance/{adr,skill,style}.schema.json`.
- **ADR-015 / ADR-021:** Every tool call is logged with a per-session UUID to `LAW/CONTRACTS/_runs/mcp_logs/audit.jsonl` (rotated at 5 MB, 5 backups).
- **ADR-038 / CMP-01:** Canonical path validation lives in `CAPABILITY/MCP/validation.py` (shared with `CAPABILITY/TOOLS/agents/skill_runtime.py`).
