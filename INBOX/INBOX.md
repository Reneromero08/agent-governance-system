<!-- CONTENT_HASH: d06ab60966a4966cc2b6996c1b0e7a51677fb1c15de6930e4832f57302c28f98 -->

# INBOX — Review & Triage Queue

Last triaged: 2026-12-04 (2 open items)

Documents land in `INBOX/` for review and triage. Once an item is built, integrated into `AGS_ROADMAP_V4.md`, promoted to its permanent home (`LAW/`, `CAPABILITY/`, `THOUGHT/LAB/`, or `MEMORY/ARCHIVE/`), or superseded, it is cleared from `INBOX/` (full history remains in Git).

## Pending Review

- `12-04-2026-06-01_MCP_CLEANUP_AND_HARDENING_REPORT.md` — 5-wave cleanup and security hardening of `CAPABILITY/MCP/` and `mcp-toolkit` (53.5% smaller, 7/7 live pure-stdlib tools, zero stdio corruption, path-traversal fixes, and real stdio protocol tests).
- `12-04-2026-04-16_CI_AND_TEST_SUITE_DESLOPIFICATION_REPORT.md` — Deep audit and cleanup of AGS CI workflows, git hooks, governance checkers, fixtures, and 141 test files (7.7x faster full push gate, 0 MB PyTorch on normal pushes).
