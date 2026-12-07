# Document Policy (Canonical INBOX Format)

**Purpose:** Define the canonical filename, metadata, content-hash, and report standards for human-facing documents in `INBOX/`. *(Consolidates archived `IMPLEMENTATION_REPORTS.md` per `ADR-046`.)*

## Scope & Storage

- **Applies to:** Human-facing implementation reports, research reports, audit summaries, and review deliverables in **`INBOX/`** (flat triage queue indexed by `INBOX/INBOX.md`).
- **Exempt paths:** `LAW/CANON/*`, `LAW/CONTEXT/*`, `LAW/CONTRACTS/_runs/*`, `NAVIGATION/CORTEX/_generated/*`, `CAPABILITY/*`, `THOUGHT/*`, `BUILD/*`, `INBOX/INBOX.md`, `INBOX/prompts/*`, and root files (`AGENTS.md`, `README.md`, `CHANGELOG.md`, `AGS_ROADMAP_V4.md`).

## Canonical Format (MANDATORY for `INBOX/*.md`)

1. **Filename:** `MM-DD-YYYY-HH-MM_DESCRIPTIVE_TITLE.md` (uppercase snake title, creation timestamp).
2. **YAML Frontmatter + Body Content Hash:**

```markdown
---
uuid: "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
title: "Descriptive Title (Human Readable)"
section: "report"            # report | research | roadmap | guide
bucket: "implementation/area"
author: "Agent|Human"
priority: "High"             # High | Medium | Low
created: "YYYY-MM-DD HH:MM"
modified: "YYYY-MM-DD HH:MM"
status: "Complete"           # Draft | Ready for Review | Archived | Complete
summary: "One-line summary of document purpose"
tags: [tag1, tag2]
---
<!-- CONTENT_HASH: <sha256_of_body_after_hash_line> -->

# Document Title
```

- **Hash rule (single source of truth):** `CONTENT_HASH` is the SHA-256 hex digest of the document body **after** the `<!-- CONTENT_HASH: ... -->` line (with leading blank lines stripped). Both `CAPABILITY/SKILLS/inbox/inbox-report-writer/hash_inbox_file.py` and `CAPABILITY/SKILLS/governance/canonical-doc-enforcer/run.py` enforce this exact digest.

## Implementation Report Checklist *(consolidated from `IMPLEMENTATION_REPORTS.md`)*

Every human-facing implementation report in `INBOX/` MUST include:
- **Signature line:** `[model-or-agent]@[system-identifier] | YYYY-MM-DD` (plus session UUID in frontmatter).
- **Executive summary & what was built:** exact files created/modified/deleted.
- **Verification & metrics:** exact commands run and verbatim pass/fail outcomes (`VERIFICATION_PROTOCOL_CANON.md`).
- **Real vs. Simulated confirmation:** explicit statement confirming production verification used real execution/data (no mocked results or synthetic fixtures presented as live verification).

## Enforcement Tooling

- **Pre-commit fast check:** `CAPABILITY/SKILLS/inbox/inbox-report-writer/check_inbox_policy.py` verifies staged `INBOX/*.md` files carry a `CONTENT_HASH` marker.
- **Full validator & fixer:** `CAPABILITY/SKILLS/governance/canonical-doc-enforcer/run.py --mode validate|fix` checks filename format, all 11 YAML fields, RFC 4122 UUID, body SHA-256 integrity, and filename ↔ `created` timestamp alignment.
- **Hash helper:** `PYTHONPATH=. python CAPABILITY/SKILLS/inbox/inbox-report-writer/hash_inbox_file.py update|verify <file>`.
