---
uuid: 00000000-0000-0000-0000-000000000000
title: "MCP Server Cleanup and Hardening Report"
section: report
bucket: reports
author: Antigravity
priority: High
created: 2026-12-04 06:01
modified: 2026-12-04 06:01
status: Complete
summary: "5-wave cleanup and security hardening of CAPABILITY/MCP/ and mcp-toolkit: 53.5% smaller, 7/7 live pure-stdlib tools, zero stdio corruption, path-traversal fixes, and real stdio protocol tests."
tags:
- mcp
- security
- governance
- cleanup
---
<!-- CONTENT_HASH: 4f16d6531b0c858f08f0dbe789993862897ed0f7747055c87cbc71a58aef6185 -->

# MCP Server Cleanup & Hardening Report

## 1. Executive Summary

A full 3-way read-only audit of all **21 files (`187.8 KiB`, `~4,900` lines)** in `CAPABILITY/MCP/`, `LAW/CONTRACTS/ags_mcp_entrypoint.py`, `CAPABILITY/SKILLS/mcp-toolkit/`, and cross-repo callers revealed that **over 60% of `CAPABILITY/MCP/` was dead weight, broken stubs, or cassette/ELO fossils**, with active security and protocol bugs:

- **Stdio JSON-RPC stream corruption:** `semantic_adapter.py:177` and `generic_cassette.py` wrote 18–26 raw `print()` lines to `sys.stdout` on semantic calls, breaking MCP stdio framing.
- **Path-traversal vulnerabilities:** `context_search` accepted unvalidated `type` values (`../CANON/CONSTITUTION`), and `validation.py` lacked traversal checks on `run_id` and dead SPECTRUM-02 `OUTPUT_HASHES.json` keys.
- **Broken launch commands & missing tool:** `python CAPABILITY/MCP/server.py` and `server_wrapper.py` crashed on import; `AGENTS.md` directed agents to `cortex_query`, which did not exist in `server.py`.
- **Silent disk pollution:** `AGSMCPServer.__init__` leaked a new `LAW/CONTRACTS/_runs/intent/<uuid>/intent.json` directory on every startup (**82 leaked dirs**), and deprecated ELO `audit.py` appended raw writes on every boot/test to `NAVIGATION/CORTEX/_generated/session_audit.jsonl` (**561 KB**).
- **JSON-RPC protocol gaps:** JSONL mode dropped parse errors without replying (hanging clients), `Content-Length` had no upper bound (OOM DoS), `ping` was unimplemented, and `selftest.py` always exited `0`.

All 5 cleanup and hardening waves have been implemented and mechanically verified (**0 failures, 0 skips, 0 warnings**).

### Verified Before / After Impact

| Metric | Before | After | Change |
|---|---:|---:|---|
| Files in `CAPABILITY/MCP/` | **21** | **15** | **-6 dead files** |
| Size / lines in `CAPABILITY/MCP/` | **187.8 KiB / ~4,900L** | **87.3 KiB / 2,354L** | **-53.5% size / -52% LOC** |
| Live working MCP tools | **4 clean / 2 partial / 5 broken** | **7 / 7 pure-stdlib** | **100% live, 0 ML/DB deps** |
| Stdout JSON-RPC pollution | **18–26 raw lines** | **0** | Verified via stdio subprocess test |
| Leaked runtime files | **82 intent dirs + 561 KB ELO log** | **0** | Cleaned & eliminated |
| Direct `python CAPABILITY/MCP/server.py` | Crashed on import | Works cleanly | Verified (`--test` passes) |

---

## 2. Changes Executed (5 Waves)

### Wave 1 — Dead Weight Removal & CMP-01 Deduplication
- **Deleted 6 dead/broken files:** `cortex_geometric.py` (294L, deprecated `LIL_Q` server), `server_wrapper.py` (131L, broken daemon wrapper), `board_roles.json` (5L, 0 main callers), `QUICKSTART.md` (90L, stale duplicate of `README.md`), `audit.py` (189L, deprecated `VECTOR_ELO` telemetry), and `semantic_adapter.py` (921L, dead cassette/Phase-3/ELO adapter).
- **Slimmed `primitives.py` (`460L → 25L`):** Kept only live `clamp_limit` and `MAX_RESULTS_PER_PAGE`.
- **Slimmed & hardened `validation.py` (`598L → 285L`):** Removed 0-caller SPECTRUM-02 functions containing path-traversal holes, added `_validate_run_id()` traversal checks to `verify_post_run_outputs()`, and wired `CAPABILITY/TOOLS/agents/skill_runtime.py` to delegate CMP-01 validation to `CAPABILITY/MCP/validation.py` (eliminating a 164-line divergent copy).
- Cleaned leaked gitignored runtime junk (`LAW/CONTRACTS/_runs/intent/` and `NAVIGATION/CORTEX/_generated/session_audit.jsonl`).

### Wave 2 — Security, Protocol & Core Server Hardening
- **`CAPABILITY/MCP/protocol.py`:** Enforced `MAX_FRAME_BYTES = 10 MiB` and `MAX_HEADER_LINES = 32`, rejected negative lengths, and supported framing headers in any order.
- **`CAPABILITY/MCP/server.py` (`1,412L → 540L`):**
  - Added `PROJECT_ROOT` `sys.path` bootstrap so direct `python CAPABILITY/MCP/server.py`, `-m CAPABILITY.MCP.server`, and `LAW/CONTRACTS/ags_mcp_entrypoint.py` all work identically.
  - Allowlisted `context_search` `type` to `("decisions", "preferences", "rejected", "open")` (closes path traversal), eliminated double file reads, and added frontmatter parsing + `clamp_limit`.
  - Fixed JSON-RPC 2.0 / MCP compliance: negotiated `protocolVersion` (`2024-11-05` / `2025-03-26`), implemented `ping` and `resources/templates/list`, emitted `-32700` parse errors with `"id": null` in **both** framed and JSONL modes, and returned `-32002` (unknown resource) / `-32602` (unknown prompt).
  - Hardened `skill_run`: accepts `name` or `category/name`, blocks `_TEMPLATE` / `_*`, runs temp I/O under `LAW/CONTRACTS/_runs/_tmp/mcp_skill_run/` via `GuardedWriter` with `finally` cleanup, enforces bounded timeouts (`1–300s`, default `60s`), and removed startup `intent/<uuid>` leaks.
  - Hardened ADR-021 logging: locked `_audit_log()` writes (`fcntl.flock`), recorded stable `connected_at` in `__init__`, and tail-read `audit.jsonl` in `session_info`.
- **`CAPABILITY/MCP/selftest.py`:** Made fail-closed (returns exit code `1` on any failure) across all live tools, resources, prompts, `ping`, and traversal guards.

### Wave 3 — Clean 7-Tool Pure-Stdlib Surface & Schema/Doc Sync
- **Retired 5 broken/stale tools** (`cassette_network_query`, `semantic_stats`, `memory`, `find_related`, `codebook_lookup`) and dead `ags://cortex/index` resource.
- **Added pure-stdlib `cortex_query`:** Ranked full-text search across `LAW/CANON/`, `LAW/CONTEXT/`, `NAVIGATION/maps/`, and `AGENTS.md` (`<40ms`, zero DB/ML deps — makes `AGENTS.md` §0.2–0.3 work as documented).
- **Rebuilt `skill_discovery` on pure stdlib:** Scans live `CAPABILITY/SKILLS/**/SKILL.md` frontmatter (excluding `_TEMPLATE`).
- Reconciled `schemas/tools.json`, `schemas/resources.json`, `claude_desktop_config.json`, `README.md`, `MCP_SPEC.md`, and `verify_governance.py` (retained `schemas/governance/{adr,skill,style}.schema.json` untouched for `critic.py`).

### Wave 4 — `mcp-toolkit` Cleanup & Local Gate Wiring
- Cleaned `CAPABILITY/SKILLS/mcp-toolkit/run.py` & `SKILL.md`: removed 3 dead placeholder operations (`build`, `adapt`, `message_board`) and stale `cortex.build.py` / `system1.db` / Windows `.lnk` / daemon `server.pid` logic; kept 4 live operations (`validate_access`, `verify_extension`, `smoke`, `precommit`).
- Updated `CAPABILITY/TESTBENCH/skills/test_mcp_toolkit.py` and wired `CAPABILITY/MCP/verify_governance.py` into `CAPABILITY/TOOLS/utilities/ci_local_gate.py --full`.

### Wave 5 — Expanded Test Coverage & Full Verification
- Expanded `CAPABILITY/TESTBENCH/01_core/test_mcp_server_governance.py` with real stdio JSONL subprocess round-trip verification (clean stdout + `-32700` parse-error reply), frame-bound DoS checks, header-order parsing, `context_search`/`canon_read`/`run_id` traversal blocking, and live `cortex_query`/`skill_discovery`/`skill_run` tests.

---

## 3. Mechanical Verification Summary

- `node CAPABILITY/TOOLS/check-canon-governance.js` → **PASSED**
- `.venv-linux/bin/python CAPABILITY/TOOLS/governance/critic.py` → **PASSED** (incl. INV-018 anti-theater AST gate)
- `.venv-linux/bin/python CAPABILITY/MCP/verify_governance.py` → **PASSED** (`ALL GOVERNANCE CHECKS PASSED`)
- `.venv-linux/bin/python LAW/CONTRACTS/ags_mcp_entrypoint.py --test` → **PASSED**
- `.venv-linux/bin/python CAPABILITY/MCP/server.py --test` → **PASSED**
- `env -u CI .venv-linux/bin/python LAW/CONTRACTS/runner.py --json` → **`29/29 passed`**
- `.venv-linux/bin/python CAPABILITY/TOOLS/utilities/push_test_plan.py --force-all-risk-groups --run --workers 4` → **PASSED (`34.62s`, 0 failures, 0 skips, 0 warnings)**
