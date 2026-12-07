# Context

**Essence ($E$):** The long-term memory and decision record of the Agent Governance System.

| Directory | Content Type | Handling |
|-----------|--------------|----------|
| `decisions/` | Active ADRs (`ADR-NNN-*.md`) | Append-first; existing edits require explicit user approval + governance ceremony (`ADR-016`). |
| `preferences/` | Active Style Preferences (`STYLE-NNN-*.md`) | Append-first; validated against `CAPABILITY/MCP/schemas/governance/style.schema.json`. |
| `archive/` | Superseded, Deprecated, or Rejected History | Immutable historical records preserved for traceability. |

## Usage
- **Read**: Use MCP `context_search`, `cortex_query` (`scope="context"`), or `context_review` (`CAPABILITY/TOOLS/utilities/review_context.py`).
- **Write**: Append new records via `CAPABILITY/SKILLS/governance/adr-create/` or following `LAW/CONTEXT/decisions/ADR-000-template.md`. Editing or archiving existing records requires explicit user instruction and governance task intent (`ADR-016`, `CONTRACT.md` Rule 5).
