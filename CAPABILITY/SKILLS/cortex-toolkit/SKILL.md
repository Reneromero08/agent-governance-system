---
name: cortex-toolkit
description: "Unified toolkit for CORTEX operations including CAS integrity verification and deterministic section summaries."
disable-model-invocation: true
---
**required_canon_version:** >=3.0.0

# Skill: cortex-toolkit

**Version:** 2.0.0

**Status:** Active

## Purpose

Unified toolkit for CORTEX operations including CAS integrity verification and deterministic section summaries.

Note: `build` and `verify_system1` operations removed in v2.0 - semantic search is now handled by the cassette network (`NAVIGATION/CORTEX/cassettes/`).

## Trigger

Use when performing any CORTEX-related operation:
- Verifying CAS blob integrity
- Generating section summaries

## Operations

| Operation | Description |
|-----------|-------------|
| `verify_cas` | Check CAS directory integrity (SHA-256 hash verification) |
| `summarize` | Generate deterministic section summaries |

## Inputs

`input.json` fields:

**Common:**
- `operation` (string, required): One of `verify_cas`, `summarize`

**For `verify_cas`:**
- `cas_root` (string, required): Path to CAS root directory

**For `summarize`:**
- `record` (object): Section metadata with `section_id`, `start_line`, `end_line` and `hash`.
- `slice_text` (string): Exact section slice text

## Outputs

`output.json` fields vary by operation:

**For `verify_cas`:**
- `status` (string): `success` or `failure`
- `total_blobs` (int): Number of blobs checked
- `corrupt_blobs` (array): List of corrupt blob details
- `cas_root` (string): Resolved CAS path

**For `summarize`:**
- `safe_filename` (string): Safe filename for summary
- `summary_md` (string): Generated summary markdown
- `summary_sha256` (string): Hash of summary

## Constraints

- Writes only to allowed output roots via GuardedWriter
- Summaries depend only on the supplied record and text
- No network access
- Read-only operations for verify_cas
- No LLM calls for summarize operation

## Fixtures

- `fixtures/basic/` - Missing CAS root fixture

**required_canon_version:** >=3.0.0
