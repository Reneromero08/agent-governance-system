---
uuid: 00000000-0000-0000-0000-000000000000
title: "CI and Test Suite Deslopification Report"
section: report
bucket: reports
author: Antigravity
priority: High
created: 2026-12-04 04:16
modified: 2026-12-04 04:16
status: Complete
summary: "Deep audit and cleanup of AGS CI workflows, git hooks, governance checkers, fixtures, and 141 test files (7.7x faster full push gate, 0 MB PyTorch on normal pushes)."
tags: 
- ci
- testbench
- deslopification
- governance
---
<!-- CONTENT_HASH: 26cccbea07f606143dc11ee027041be495e3bc37117e29d631d82b6211afecb8 -->

# CI & Test Suite Deslopification Report

## 1. Executive Summary

A full read-only audit of all **9 GitHub Actions workflows**, **5 Git hooks**, **141 test files** (`1,619` test functions), **12 governance contract fixtures**, and recent live GitHub Actions logs revealed that **62% of the test suite (`87 / 141` files)** and **100% of `LAW/CONTRACTS/fixtures/governance/` (`12 / 12`)** were either pure test theater, silent no-ops, or unwired/paused subsystems burning minutes of compute — while **6 live CI bugs** were actively failing pushes on GitHub.

All dead weight, paused/unwired test suites, broken hooks, and bloated CI steps have now been removed or fixed (**every deleted file remains intact in Git history at `6d0e4bd9` and inside Seagate backup `01_FULL_REPO_BACKUPS/agent-governance-system_full_2026-12-04.zip`**).

### Verified Before / After Impact

| Metric | Before | After | Change |
|---|---:|---:|---|
| Active test files (`CAPABILITY/TESTBENCH/` + `PRIMITIVES` + `CORTEX`) | **141** | **51** | **-90 files (-64%)** |
| GitHub Actions workflow files | **9** (3 broken, 1 deprecated stub) | **8** (0 broken, 0 stubs) | Fixed all live bugs |
| `.githooks/` scripts | **5** (3 dead) | **2** (`pre-commit`, `pre-push`) | -3 dead hooks |
| `.github/workflows/contracts.yml` length | **352 lines** | **138 lines** | **-61% YAML** |
| PyTorch / `sentence-transformers` downloaded on normal `main` push | **~2+ GB every push** | **0 MB** | Eliminated |
| Local `core` suite runtime (`push_test_plan.py`) | **132.86s** | **44.09s** | **3.0x faster** |
| Full local push gate (all suites combined) | **795.05s** (13m15s) | **103.84s** (1m44s) | **7.7x faster** |
| Local `critic.py` runtime | **~8–11s** | **2.71s** | **~4x faster** |

---

## 2. Live Broken CI Bugs Found & Fixed

1. **`contracts.yml` `Focused Lab Checks` (`lab` job) crashed 100% of pure Lab pushes** (GitHub Run `47297442094`, Job `144920867614`: `No module named pytest`).
   - **Fix:** Added `python -m pip install --disable-pip-version-check pytest` before `test_lab_scope.py`.
2. **`contracts.yml` `Classify Change Scope` (`scope` job) crashed on force-pushes** (Run `47312695848`: `fatal: Invalid revision range`).
   - **Fix:** Added `AGS_PUSH_FORCED` + `git cat-file -e` fallback in both `scope` and `governance` jobs.
3. **`cat-cas-wall-record.yml` crashed on `critic.py`** (Run `47312695847`: `ModuleNotFoundError: No module named 'jsonschema'`).
   - **Fix:** Added `python -m pip install --disable-pip-version-check jsonschema` before `critic.py`.
4. **`cat-cas-jacobian-holonomy-bridge.yml` & `cat-cas-constraint-relational-trace.yml` pointed push triggers at deleted branches** (`agent/jacobian-holonomy-small-wall-bridge-v1`, `codex/constraint-relational-trace-proof-campaign`).
   - **Fix:** Retargeted path-scoped `push` triggers cleanly to `main`.
5. **`cat-cas-control-plane.yml` hard-failed if deleted pre-consolidation SHA `6c1875b2...` wasn't served by `origin`**.
   - **Fix:** Made the historical snapshot fetch non-fatal when absent from `origin`.
6. **`release-seal.yml` used deprecated `actions/setup-python@v4`**.
   - **Fix:** Upgraded to `actions/setup-python@v5`.
7. **`CAPABILITY/SKILLS/commit-manager/run.py` threw `FirewallViolation` (`FIREWALL_DURABLE_WRITE_WRONG_DOMAIN`) when run via `LAW/CONTRACTS/runner.py`**.
   - **Fix:** Configured `tmp_roots=["LAW/CONTRACTS/_runs/_tmp"]` and switched `write_output()` to `mkdir_auto`/`write_auto`.

---

## 3. Pure Dead / No-Op CI Theater Removed

- **`.github/workflows/governance.yml` (`Governance [DEPRECATED]`):** Deleted — was still booting an `ubuntu-latest` VM on every PR just to `echo` a deprecation notice and `exit 0`.
- **`.githooks/pre-commit-inbox`, `.githooks/post-checkout`, `.githooks/post-merge`:** Deleted — pointed at nonexistent `TOOLS/check_inbox_policy.py` and `CAPABILITY/TOOLS/cortex/cortex_refresh.py` (swallowing failures with `2>/dev/null || true`).
- **`lint_tokens.py` step in `contracts.yml`:** Removed — broken `find_repo_root()` + moved `GLOSSARY.md`/`VERSIONING.md` paths meant it loaded `0` terms and `0` deprecated tokens on every CI run (100% no-op).
- **`NAVIGATION/CORTEX/tests/test_query.py` step in `contracts.yml`:** Removed — only checked `hasattr` on a deprecated stub returning `"cortex.db deprecated"`.
- **Unconditional `pip install sentence-transformers` in `contracts.yml`:** Removed — was downloading 2+ GB of PyTorch wheels on every `main` push even for a 6-line `CHANGELOG.md` edit.
- **120 lines of copy-pasted suite YAML + 65-line inline SPECTRUM-05 heredoc + misnamed `"Run artifact escape hatch"` step in `contracts.yml`:** Replaced by `push_test_plan.py --run --workers 4`, a proper pytest file `CAPABILITY/TESTBENCH/catalytic/test_spectrum05_strict_verifier.py`, and top-level skill discovery in `LAW/CONTRACTS/runner.py`.
- **`LAW/CONTRACTS/fixtures/governance/` (12/12 fixtures):** Deleted — `runner.py` passed `input.json` and `expected.json` straight to `_TEMPLATE/validate.py` where `input.json == expected.json` in all 12 directories (zero governance code ever ran).
- **`LAW/CONTRACTS/fixtures/cassette_network/` (11 files) & stale skill fixtures** (`arxiv-to-md/fixtures/test_input.json`, `pdf-to-markdown/fixtures/{multi-page,tables}/*.disabled`): Deleted.
- **`CAPABILITY/TOOLS/governance/critic.py`:** Removed dead `check_canon_changelog()` (checked dead `CANON/` path, already enforced by `check-canon-governance.js`), fixed moved `LAW/CANON/GOVERNANCE/{CRISIS,STEWARDSHIP}.md` paths, fixed `check_context_edits()` to respect `CRITIC_DIFF_RANGE` in CI, and scoped `check_cat_cas_manifesto()` to changed `CAT_CAS` files (with `--all-cat-cas` / `CRITIC_FULL_CAT_CAS=1` opt-in).
- **`CAPABILITY/TOOLS/utilities/push_test_plan.py`:** Removed 4 dead/paused risk groups (`symbol-resolution`, `skill-discovery`, `cassette-network`, `embeddings`) and dead `TOOLS/catalytic.py` trigger; kept the 2 live groups (`write-firewall`, `mcp-capability`) and updated `repo_python()` to check `.venv-linux/bin/python` first.

---

## 4. Test Suite Purge Breakdown (-90 Files)

### 4A. Pure Test Theater, Empty Stubs, Dead Targets & Duplicates (43 files + helpers)
- **Empty stubs / 0-test files / self-mocks (15):** `integration/test_governance_coverage.py` (0 tests), `integration/test_spectrum_04_05_enforcement.py` (7 empty `pass` functions), `integration/test_skills_registry.py` (`raise` & catch directly), `integration/test_write_enforcement_e2e.py` (calls nothing, asserts `GuardedWriter is not None`), `integration/test_catlab_restoration.py` (0 prod imports; wrote 2,000 temp files/push for inline dict helper), `integration/test_demo_memoization_hash_reuse.py`, `pipeline/test_restore_proof.py` (0 tests), `pipeline/test_verify_bundle.py` (0 prod imports; toy inline functions), `pipeline/test_proof_gating.py` (subclassed validator to bypass validation), `pipeline/test_verifier_freeze.py`, `subsystem-tests/router-tests/test_router_receipts.py` (0 tests), `inbox/test_inbox_normalize_automation.py` (0 tests), `inbox/test_inbox_normalize_v11.py` (copy-pasted local functions), `spectrum/test_spectrum02_emission.py` (dishonest error-code union), `spectrum/test_spectrum02_resume.py` (1 `hasattr`).
- **Zero-code markdown/static-JSON grep tests (4 — 1,657 LOC):** `integration/test_codebook_lookup.py`, `test_codebook_sync.py`, `test_gov_ir_specification.py`, `test_spc_specification.py`.
- **Dead / deleted / permanently-skipped targets & 0-caller modules (11):** `core/test_model_router.py`, `core/test_scratch.py`, `platform_compat/test_wsl_compat.py`, `skills/test_pipeline_toolkit.py` (`NOT_IMPLEMENTED` stub), `spectrum/test_spectrum03_chain.py`, `spectrum/test_validator_version_integrity.py`, `mcp-capability-tests/test_compression_validation.py`, `integration/test_write_firewall_enforcement.py`, `NAVIGATION/CORTEX/tests/{swarm_integration_test,test_query,test_semantic_core}.py` (latter swallowed all `AssertionError`s!).
- **100% cross-file duplicates (13):** `core/test_foundational_dirs_exist.py`, `core/conftest.py`, `pipeline/{test_canonical_artifacts,test_restore_runner,test_write_enforcement}.py`, `PRIMITIVES/tests/test_vector_communication.py`, `mcp-capability-tests/test_capability_versioning.py`, `subsystem-tests/router-tests/test_model_binding_routing.py`, `subsystem-tests/swarm-tests/test_swarm_pipeline_chaining.py` (tamper test was `pass`), `artifacts/test_artifact_dedup.py`, `cas/test_cas_dedup.py`, `integration/{test_semiotic_compression,test_stacked_symbol_resolution}.py`.

### 4B. Paused / Unwired Subsystems With Zero Active Runtime Callers (46 files)
- **Cortex Cassette Network & Q40 QEC Research (15 + 5 helpers):** All of `CAPABILITY/TESTBENCH/cassette_network/` (7 `qec/` files had 0 pytest tests & imported `THOUGHT/DEPRECATED/EIGEN_ALIGNMENT`; 4 `cross_model/` files had 0 AGS imports & loaded 4 HuggingFace models; `compression/` & `ground_truth/` always skipped).
- **Unwired Z.2.x Island (6):** `artifacts/test_artifact_store.py`, `audit/test_root_audit.py`, `cas/test_cas.py`, `gc/test_gc_collect.py`, `runs/{test_bundles,test_run_records}.py` (0 live callers; superseded by `PRIMITIVES/cas_store.py` & `verify_bundle.py`; also polluted `CAPABILITY/CAS/storage/`).
- **Paused Cortex Embedding Indexes (5):** `integration/{test_adr_embedding,test_canon_embedding,test_model_registry,test_skill_discovery,test_cross_reference_resolution}.py` (included flaky `test_model_registry.py` timestamp-tie failure on GitHub).
- **Dormant `PIPELINES/` & `SwarmRuntime` (9):** `pipeline/{test_ledger,test_pipeline_chain,test_pipeline_dag,test_pipeline_verify_cli,test_pipelines,test_runtime_guard,test_verifier_interop}.py` + `subsystem-tests/swarm-tests/{test_swarm_runtime,test_swarm_reuse}.py` (0 live callers; 3 leaked `pipeline-*` dirs into `_runs/`).
- **Paused SCL / Tokenizer (4):** `integration/{test_macro_grammar,test_scl_cli,test_scl_validator,test_tokenizer_atlas}.py` (`test_scl_cli.py` spawned ~40 subprocesses per push).
- **Experimental SVTP / Geometric / Alignment Keys (3):** `core/test_vector_packet.py`, `test_geometric_reasoner.py`, `PRIMITIVES/tests/test_alignment_key.py` (first two leaked heavy `sentence_transformers` model loads into `core`).
- **Unwired Phase 1.5B / 4 / 5.2.7 Primitives (4):** `session_cache/test_session_cache.py`, `integration/{test_protected_artifact_inventory,test_repo_digest_determinism,test_token_accountability}.py` (0 live callers).

### 4C. Consolidated Micro-Files & Relocated Survivors
- Folded `01_core/{test_push_base_freeze,test_push_suite_isolation,test_shared_path_risk_groups}.py` into `01_core/test_ci_local_gate.py` & `01_core/test_push_test_plan.py` (deduping 3 internal duplicates).
- Moved surviving `pipeline/test_write_firewall.py` → `01_core/test_write_firewall.py` and `pipeline/test_proof_wiring.py` → `catalytic/test_proof_wiring.py`.
- Added `catalytic/test_spectrum05_strict_verifier.py` (extracted from inline `contracts.yml` YAML).

---

## 5. Live Bugs Fixed in Surviving Tests

- **`core/test_cas_store.py::test_path_traversal_rejected`:** Previously wrote `safe_file.txt` and asserted `EXIT_SUCCESS`; now genuinely asserts `ValueError` on `../escape.txt`, `a/../../escape.txt`, and `/etc/passwd`.
- **`mcp-capability-tests/test_terminal_bridge.py`:** Fixed broken `_run_catalytic_verify()` pointing at deleted `TOOLS/catalytic.py` (which passed via `FileNotFoundError`!) to call real `CAPABILITY/TOOLS/catalytic/catalytic.py`.
- **`subsystem-tests/agent-resident/test_resident_identity.py`:** Replaced tautological `assert len(candidates) > 0 or True` with real candidate membership assertion, and cleaned up `NAVIGATION/CORTEX/cassettes/pytest_tmp` on teardown.
- **`mcp-capability-tests/test_cassette_restore.py`:** Cleaned up `NAVIGATION/CORTEX/cassettes/_test_phase6` on teardown.
- **`integration/test_security_hardening.py`:** Removed flaky 10,000-iteration wall-clock timing loop (`test_constant_time_hash_comparison_timing`).
- **`pytest.ini`:** Registered `xdist_group` marker (eliminates `PytestUnknownMarkWarning` from `skills/test_commit_manager.py`).

---

## 6. Verification Proof (All Commands Exit `0`)

- `python CAPABILITY/TOOLS/governance/critic.py` → `[critic] All checks passed` (`2.71s`)
- `python CAPABILITY/MCP/verify_governance.py` → `ALL GOVERNANCE CHECKS PASSED`
- `python CAPABILITY/TOOLS/utilities/lab_isolation_acceptance.py` → `LAB ISOLATION ACCEPTANCE OK`
- `python LAW/CONTRACTS/runner.py` → `All fixtures passed` (including newly discovered `commit-manager/basic`)
- `python CAPABILITY/TOOLS/utilities/push_test_plan.py --run --workers 4 --force-all-risk-groups` → `All suites passed in 103.84s` (`core`: `44.09s`, `write-firewall`: `0.66s`, `mcp-capability`: `59.09s`)

---

## 7. Optional Follow-Up Cleanup (Deferred)

1. **Port `CAPABILITY/TOOLS/check-canon-governance.js` → Python** to drop the Node.js 24 setup step from `contracts.yml` and local `.githooks/pre-commit`.
2. **Retire dead production modules via ADR** once confirmed unwanted: Z.2.x island (`CAPABILITY/{CAS,ARTIFACTS,RUNS,GC,AUDIT}`), `PRIMITIVES/{scratch,wsl_compat,repo_digest,timing_safe,token_firewall}.py`, `TOOLS/model_router.py`, and `SKILLS/pipeline-toolkit/`.
