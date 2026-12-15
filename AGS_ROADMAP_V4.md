---
title: AGS Roadmap V4 (Remaining Work Only)
version: 4.6.2
last_updated: 2026-12-15
scope: Open work and historical milestones for governance, research and agent coordination
style: agent-readable, task-oriented, minimal ambiguity
status: Active
supersedes: AGS_ROADMAP_MASTER.md (deprecated)
notes:
  - Every task must produce: tests + receipts + report.
  - Write scope must be explicitly allowlisted per ticket.
  - LAB is the safe zone; CANON requires maximal constraint.
---

# AGS Roadmap V4 — Remaining Phases

The version above tracks this document. Release tags have their own [signed records](NAVIGATION/PROOFS/RELEASES/). Start with the [feature map](NAVIGATION/maps/FEATURE_MAP.md) for current commands and the [Lab index](THOUGHT/LAB/LAB_INDEX.md) for research.

The [Swarm inventory](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) links delegation research across projects. The [board](THOUGHT/LAB/_refactor/handoffs/README.md) carries cross-project requests and evidence. The runtime integration below remains a separate goal.

## Completed Phases (Summary)

| Phase | Name | Status | Notes |
|-------|------|--------|-------|
| 1.1–1.7 | Integrity Gates & Repo Safety | COMPLETE | `critic.py`, `runner.py`, pre-commit/pre-push hooks |
| 2.1–2.4 | CAS, Write Firewall & Git Hygiene | COMPLETE | `GuardedWriter`, `ADR-034`, `ADR-045` |
| 3 | CAT Chat (Deterministic Chat) | CORE COMPLETE | Consolidated under `THOUGHT/LAB/AGENTS/cat_chat` |
| 4.1–4.6 | Catalytic Architecture (`CMP-01`, `SPECTRUM-02..06`) | COMPLETE | Active Canon & verified in CI |
| 5 | Vector / Symbol Integration (`SPC`, `GOV-IR`, `Codebook Sync`) | COMPLETE | Protocol docs in `NAVIGATION/CORTEX/docs/`, code in `CAPABILITY/TOOLS/spc/` & `NAVIGATION/CORTEX/network/` |
| 6 | Cassette Network | PROTOTYPE | Optional local data. See [Cortex](NAVIGATION/CORTEX/README.md). |
| 7 | Vector ELO (`elo_db`, `elo_engine`, `elo_dashboard`) | CORE COMPLETE | Salvaged & hardened in `ADR-046` |
| 8.0–8.5 | Resident AI (Vector Memory) | PROTOTYPE | Live integration remains open in `3.11.9. |
| Crypto Safe | Repo sealing | HISTORICAL | `v3.9.0` used the first manifest format. See [verification limits](NAVIGATION/PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md). |
| 3.9 (P1) | Formula V4 EEG Validation (THINGS-EEG + EEGBCI) | PHASE 1 COMPLETE | Synthetic pass / real-data null; open follow-ups 3.9.7–3.9.9 below |
| 3.10 | Catalytic Space Complexity Lab (`CAT_CAS`) | COMPLETE | 3.10.1–3.10.7 complete (incl. 12.5x Catalytic KV Cache) |
| Dec 2026 | CI, testbench and governance refactor (`ADR-041`–`046`) | IMPLEMENTED | The [current MCP interface](CAPABILITY/MCP/MCP_SPEC.md#2-tools) includes 12 tools, four for the Lab board. |

---

# Global Definition of Done

Every task must produce:
- [ ] All relevant tests pass (`0` failures, `0` skips, `0` warnings)
- [ ] Verbatim receipts / command outputs recorded (`INV-016`–`INV-020`)
- [ ] Human-readable report in `INBOX/` when significant (`DOCUMENT_POLICY.md`)
- [ ] Explicit write scope respected

---

# Phase 2: Swarm Architecture

**Purpose:** Multi-agent coordination with delegated, receipt-gated task execution.  
**Status:** NOT STARTED  
**Priority:** P2 (experimental until proven; design spec at `NAVIGATION/CORTEX/docs/DISTRIBUTED_PROOF_OF_THOUGHT.md` + `CAPABILITY/PIPELINES/model_router.py`)

## 2.1 Swarm Primitives (Z.6)
- [ ] 2.1.1 Test MCP tool calling with 0.5B models (Z.6.1)
- [ ] 2.1.2 Task queue primitives (dispatch/ack/complete) (Z.6.2)
- [ ] 2.1.3 Chain of command (escalate/directive/resolve) (Z.6.3)
- [ ] 2.1.4 Governor pattern for tiny workers (Z.6.4)
- [ ] 2.1.5 Wire `CAPABILITY/PIPELINES/model_router.py` with `swarm.schema.json`-enforced `CAPABILITY/PIPELINES/swarm_runtime.py` (`NAVIGATION/CORTEX/docs/DISTRIBUTED_PROOF_OF_THOUGHT.md`), iterating experimental swarm runs in `THOUGHT/LAB/AGENTS/turbo_swarm/` without tripping main governance

## 2.2 Delegation Protocol (D.1)
- [ ] 2.2.1 Define JSON directive schema (`task_id`, `model_class`, `allowed_paths`, `read_paths`, `deliverable_types`, `required_verifications`)
- [ ] 2.2.2 Define Worker Receipt schema (`touched_files`, `produced_artifacts` CAS refs, `patch_ref`, `assumptions`, `errors`, `verdict`)
- [ ] 2.2.3 Require patch-first outputs for tiny models (no direct writes unless allowlisted)
- [ ] 2.2.4 Define fail-closed Verifier (validate allowlists, apply patch deterministically, run tests, emit receipts)

## 2.3 Delegation Harness (D.2)
- [ ] 2.3.1 One golden delegation job (tiny worker → Governor verifies + applies → deterministic receipts)
- [ ] 2.3.2 Negative tests (out-of-scope write, missing receipt fields, non-deterministic ordering → FAIL)

---

# Phase 3: System Evolution (Omega)

**Priority:** P3 (ongoing long-horizon backlog)

## 3.1–3.3 Performance, Scale & UX
- [ ] 3.1.1 Incremental indexing & query result caching
- [ ] 3.1.3 Compression metrics dashboard
- [ ] 3.2.1 Multi-cassette federation & temporal queries
- [ ] 3.2.3 Receipt compression
- [ ] 3.3.1 Automatic symbol extraction & smart slice prediction
- [ ] 3.3.3 Provenance graph visualization & ZK-proofs research
- [ ] 3.3.5 Holographic Torus Visualizer (LOW)

## 3.4 CAT Chat Graduation *(consolidated under `THOUGHT/LAB/AGENTS/cat_chat`)*
- [ ] 3.4.1 Re-evaluate E-score vs response quality correlation and PCA clustering (`Df=22`) if CAT Chat is graduated from `THOUGHT/LAB/AGENTS/cat_chat/`

## 3.5 ESAP — Eigenvalue Spectrum Alignment Protocol *(consolidated under `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/alignment/`)*
- [ ] 3.5.1–3.5.6 Implement full ESAP (`ANCHOR_SET`, `SPECTRUM_SIGNATURE`, `ALIGNMENT_MAP`), benchmark vs `vec2vec` (`arXiv:2505.12540`), integrate as cassette handshake artifact, and test `Df × α = 8e ≈ 21.746` telemetry

## 3.6 ELO Monitoring (from Phase 7)
- [ ] 3.6.1 Export ELO metrics to Prometheus/Grafana (`CAPABILITY/TOOLS/elo_dashboard.py`)
- [ ] 3.6.2 Add echo-chamber alerts (low-ELO content accessed frequently)

## 3.7 Vector Execution (Long-Horizon, Design-Only)
- [ ] 3.7.1–3.7.5 Code vector representation, Vector ISA + interpreter, hybrid runtime + fallback, `SPECTRUM-V` verification

## 3.8 Cassette Network Global Protocol (`NAVIGATION/CORTEX/docs/CASSETTE_NETWORK_THEORY.md`)
- [ ] 3.8.1–3.8.5 Internet-scale `snp://` URIs, remote sync, P2P DHT discovery, multi-language SDKs, DAO governance spec

## 3.9 Formula V4 EEG Follow-Ups (`THOUGHT/LAB/FORMULA/baselines/v4/eeg/`)
- [ ] 3.9.7 Multi-subject extension for Task 2 (50 subjects in `ds003825`)
- [ ] 3.9.8 Find genuine Eureka/insight EEG dataset to replace target-detection proxy
- [ ] 3.9.9 Find flow-state EEG dataset with adequate sampling rate (≥ 500 Hz)

## 3.11 Core Infrastructure & Governance Backlog
- [ ] 3.11.1 Unified deep CAS reference-graph traversal across `CAPABILITY/GC/gc.py` and `CAPABILITY/AUDIT/root_audit.py` + equivalence test
- [ ] 3.11.2 Cross-process GC locking + explicit operator acknowledgement & ledger logging for `allow_empty_roots=True`
- [ ] 3.11.3 Content-hash addressed receipts (`sha256:<digest>.json`) with run-directory pointers and receipt compression
- [x] 3.11.4 Salvage & fix `canonical-doc-enforcer`, unify `CONTENT_HASH` convention, and add `validate.py` + fixture (`ADR-046`)
- [x] 3.11.5 Rebuild `CAPABILITY/MCP/server.py` and align `mcp-toolkit` (`7e5477ce`, `64c00116`). The initial eight tools preceded board integration.
- [ ] 3.11.6 Automated end-to-end agent onboarding / bootstrap CI test
- [ ] 3.11.7 Add Pre-ELO vs Post-ELO retrieval regimes to `NAVIGATION/PROOFS/COMPRESSION/proof_compression_run.py` and remove its `_tmp` script dependency
- [ ] 3.11.8 Archive historical `CHANGELOG.md` entries into `MEMORY/ARCHIVE/changelogs/` if root changelog growth becomes excessive
- [ ] 3.11.9 Wire live `resident.db` + lightweight auto-refreshed summary index (`RESEARCH_INDEX.md`, `DIRECTION_LOCK.md`, `FINDINGS_*.md`, `ADR-*.md`) and daily Linux agent MCP config (`LAW/CONTRACTS/ags_mcp_entrypoint.py`)
- [ ] 3.11.10 Wire salvaged ELO ranking (`CAPABILITY/PRIMITIVES/elo_{db,engine}.py`) into live MCP `cortex_query` (`CAPABILITY/MCP/server.py`): log search hits under `LAW/CONTRACTS/_runs/mcp_logs/` and feed `elo_engine.process_search_log()` for deterministic, zero-ML ELO-weighted re-ranking (feeds §3.11.7)
- [ ] 3.11.11 Add live `TokenReceipt` telemetry (`CAPABILITY/PRIMITIVES/token_receipt.py`, `LAW/CANON/SEMANTIC/TOKEN_RECEIPT_SPEC.md`) to MCP `canon_read`, `context_search`, and `cortex_query` calls for auditable token-savings proofs
- [ ] 3.11.12 Expand MCP `governance_check` (`CAPABILITY/MCP/server.py`) into a single-call agent preflight by adding live `CAPABILITY/PRIMITIVES/preflight.py` hashes (`canon_sha256`, `cortex_sha256`), `canonical-doc-enforcer` status, and `ADR-040` staged-route checks alongside in-process `critic.check_canon_governance()`

## 3.12 Persistent Self-Model & Operational Autonomy (L0–L5)
- [ ] 3.12.1 Persistent self-model state object (identity laws, mission vector, open loops, active constraints, known uncertainties)
- [ ] 3.12.2 Perception–action & self-evaluation loop within invariant boundaries
- [ ] 3.12.3 Earned Autonomy Ladder (`L0` suggest → `L1` diffs → `L2` small approved diffs → `L3` gated batches → `L4` eval-proved self-improvements → `L5` budgeted eval-gated self-tasking)
- [ ] 3.12.4 Non-retraining latent memory weights ("weights-on-top-of-weights" across RAM/SSD/CPU/GPU)

## 3.13 Long-Horizon Constitutional Architecture (50-Year Horizon)
- [ ] 3.13.1 Formal canon semantics / machine-verifiable DSL (`NAVIGATION/CORTEX/docs/GOV_IR_SPEC.md` + `LAW/SCHEMAS/gov_ir.schema.json` + `CAPABILITY/TOOLS/spc/` reference tooling) compiling to proofs; prototype new GOV-IR/SPC iterations in `THOUGHT/LAB/` before promoting to Canon via ADR
- [ ] 3.13.2 Time-aware temporal versioning & automatic sunset clauses
- [ ] 3.13.3 Canon federation (cross-canon dependency resolution & arbitration)
- [ ] 3.13.4 Adversarial agent modeling & Byzantine fault-tolerant multi-agent consensus
- [ ] 3.13.5 Multi-agent economic incentives (skill reputation, fixture-coverage bounties)
- [ ] 3.13.6 Emergent-pattern promotion path (experiment → canonical skill) & automated canon-vs-behavior drift diffing

---

# Success Metrics

| Metric | Target |
|--------|--------|
| Repo seal (`LAW/CONTRACTS/_keys/release.pub`) | A signed inventory for the candidate, including link targets and submodule commit IDs |
| Seal verification | Verify the signature and compare the full tracked set at the tag. Record exceptions explicitly. |
| Swarm delegation | Deterministic worker receipts (Phase 2) |
| ELO convergence | Variance < 10% after 100 sessions (§3.6 / §3.11.7) |

---

# Changelog

| Version | Date | Changes |
|---------|------|---------|
| 4.6.2 | 2026-12-15 | Clarified live MCP tools, Swarm ownership, optional memory and release verification. |
| 4.6.1 | 2026-12-06 | Added post-`ADR-046` expansion items: §2.1.5 (`model_router` + `swarm_runtime` + `THOUGHT/LAB/TURBO_SWARM` prototyping), §3.11.10 (live MCP `cortex_query` ELO feedback loop), §3.11.11 (MCP `TokenReceipt` telemetry), §3.11.12 (single-call MCP `governance_check` preflight), and `CAPABILITY/TOOLS/spc/` + Lab prototyping path in §3.13.1. |
| 4.6.0 | 2026-12-06 | Archived completed Phase 1 Crypto Safe, EEG Phase 1, and CAT_CAS 3.10 details into summary table; marked §3.11.4–§3.11.5 complete (`ADR-046`); fixed `release.pub`, `THOUGHT/DEPRECATED/` paths, and removed retired LITE-pack metric. |
| 4.5.2 | 2026-12-03 | Added Sections 3.11–3.13 consolidating confirmed unbuilt core backlog, Persistent Self-Model (L0–L5), and 50-Year Constitutional Architecture. |
| 4.5.0 | 2026-12-03 | Completed Catalytic Space Complexity Lab (`3.10.1`–`3.10.7`) and Formula V4 EEG Phase 1 (`3.9.1`–`3.9.6`). |
| 4.3.0 | 2026-02-03 | Phase 1 Crypto Safe COMPLETE (`v3.9.0`). |
| 4.0.0 | 2026-01-30 | Created V4 roadmap containing remaining phases only; supersedes `AGS_ROADMAP_MASTER.md`. |

*Roadmap v4.6.1 — 2026-12-06*
