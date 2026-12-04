---
id: "ADR-044"
title: "Retire Redundant Utility Stubs (file-analyzer, test-primitives) and Harden Lab Utility Skills"
status: "Accepted"
date: "2026-12-03"
confidence: "High"
impact: "Low"
tags: ["governance", "skills", "utilities", "retirement"]
---

# ADR-044: Retire Redundant Utility Stubs (`file-analyzer`, `test-primitives`) and Harden Lab Utility Skills

## Context

An audit of `CAPABILITY/SKILLS/utilities/` separated genuinely useful lab/AGS utilities from non-functional or redundant stubs:

- **Retained and repaired (5 skills):** `doc-merge-batch-skill` (fixed corrupted `SKILL.md` tail and undefined `quarantine_root`), `arxiv-to-md` (added ADR-017 `run.py`/`validate.py`/`fixtures/basic/` and tar-slip safe extraction), `pdf-to-markdown` (fixed PyMuPDF bold/italic font bitmasks, `dry_run` fixture support, promoted to `Active`), `prompt-runner` (removed broken hard dependency on deleted `SECTION_INDEX.json`), and `skill-creator` (accepted AGS ADR-017 frontmatter keys in `quick_validate.py` and wired real validation in `run.py`).
- **Retired (2 redundant stubs):**
  - `CAPABILITY/SKILLS/utilities/file-analyzer/`: top-level `run.py` was an empty echo stub and `scripts/run.py` was a legacy Dec-2025 `gemini --prompt` wrapper targeting deleted `swarm-governor`/`launch-terminal` paths; modern agents inspect repositories natively.
  - `CAPABILITY/SKILLS/utilities/test-primitives/`: inline copy-pasted self-test that never imported `CAPABILITY/PRIMITIVES/`, failed when `dry_run: false`, and duplicated real unit/integration tests already enforced in `CAPABILITY/TESTBENCH/`.

## Decision

1. **Remove redundant stubs:** Remove `CAPABILITY/SKILLS/utilities/file-analyzer/` and `CAPABILITY/SKILLS/utilities/test-primitives/` (preserved in Git history).
2. **Tighten write-surface tests:** Remove `CAPABILITY/SKILLS/utilities/test-primitives/run.py` from `ALLOWED_RELATIVE_FILES` in `CAPABILITY/TESTBENCH/integration/test_no_raw_writes.py`.
3. **Keep and fix lab-useful utilities:** Retain `arxiv-to-md`, `pdf-to-markdown`, `doc-merge-batch-skill`, `prompt-runner`, `skill-creator`, and `doc-update`.

## Consequences

- Eliminates misleading echo/duplicate stubs while turning the lab-useful utility skills into working ADR-017 skills.
