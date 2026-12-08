# SubQ Savant 1.4 -- Scoped Phase-2 Full-Code Refactoring & Seam Integrity Audit

**STRICT SCOPE: REFACTORING & INTEGRITY ONLY. Do NOT propose new scientific experiments or features.**
Another agent is working inside `CAT_CAS/active/`, so do NOT touch `CAT_CAS/active/`.
Do NOT modify any repository files (read-only audit; you have read-only shell access rooted at `THOUGHT/LAB`).

We just executed the 5-door `THOUGHT/LAB/` restructure (`CAT_CAS/`, `ORACLE/`, `FORMULA/`,
`EIGEN_HOLO/`, `AGENTS/` + `_lib/`, `_schemas/`, `_archive/`, `_refactor/`) and completely
dissolved `THOUGHT/DEPRECATED/` (all 1,545 files SHA-256 verified and absorbed).

This pack gives you the **live post-merge Python code** across:
1. Shared `THOUGHT/LAB/_lib/` (`env_paths.py`, `receipt.py`, `formula.py`, `spectral.py`, `stats.py`) & `_schemas/`.
2. `EIGEN_HOLO/` Python bindings (`_lib/qgt_lib/python/`), alignment libs, `.holo` codecs, and weight pipelines.
3. `FORMULA/active/v2_3/_meta/*.py` (the active protocol validators) + `FORMULA/_lib/spc/`.
4. `AGENTS/` & `ORACLE/` integration-seam modules (`cat_chat`, `feral_resident`, `commonsense`, `feral_resident`, `turbo_swarm`, `model_tests`, `market_bot`, `oracle`).

Deliver a crisp, unflinching, line-number-grounded Markdown refactoring report with these exact 4 sections:

## 1. Post-Merge Broken Imports, Hardcoded Paths & Seams in `EIGEN_HOLO/`
- Identify every broken relative/cross-project import, stale `THOUGHT/DEPRECATED/` or `HOLO_WEIGHTS/` or `EIGEN_BUDDY/` reference, hardcoded `D:\`/`E:\`/`F:\` drive letter, or shape/API mismatch across `EIGEN_HOLO/eigen_buddy/`, `EIGEN_HOLO/holo/`, and `THOUGHT/LAB/_lib/qgt_lib/python/`.
- Distinguish **live active entrypoints that MUST be wired to `_lib/env_paths.py`** vs. **historical scripts to leave frozen**.

## 2. Line-Level Audit of `FORMULA/active/v2_3/_meta/*.py` & `THOUGHT/LAB/_lib/*.py`
- Audit `validate_verdict.py`, `generate_index.py`, `lint_packet.py` (and any sibling `_meta/*.py`) for silent validator bugs, broken relative paths after moving `v2_3/` -> `active/v2_3/`, or Prime Rule leaks.
- Audit our brand-new `THOUGHT/LAB/_lib/{env_paths,receipt,formula,spectral,stats}.py` for any edge-case bugs, subtle API traps, or missing assertions.

## 3. Integration Seam Audit across `AGENTS/` & `ORACLE/`
- Audit the exact cross-project seams created/affected by the 5-door restructure:
  - `AGENTS/cat_chat/` <-> `AGENTS/commonsense/CODEBOOK.json` (plus any stray nested `AGENTS/cat_chat/THOUGHT/LAB/CAT_CHAT/_generated/` path bug!)
  - `AGENTS/feral_resident/` <-> `EIGEN_HOLO/eigen_buddy/feral/reasoner.py` & `AGENTS/turbo_swarm/`
  - `AGENTS/market_bot/` <-> `AGENTS/market_bot/compass_agi/` & `AGENTS/cat_chat/`
  - `AGENTS/model_tests/scripts/tool_executor_v2.py` (hardcoded `http://10.5.0.2:1234` / endpoints)
  - `ORACLE/visualizer/server.py` & `ORACLE/engines/*.py` (`CAT_CAS` imports, health check, cross-platform paths).

## 4. Exact Prioritized Refactoring Fix List (P0 / P1 / Stop Line)
Give a tight, surgical checklist for the **final refactoring sweep before running `ci_local_gate.py --full`**:
- **P0 (Must fix now -- broken imports, validator bugs, stray nested dirs, hardcoded paths in live entrypoints):** exact `file:line` -> exact fix.
- **P1 (Quick high-value smoke tests to add):** exact smoke checks we can run deterministically without external GPU/LLM servers.
- **STOP LINE:** explicitly declare what is **DONE** and should NOT be refactored further.
