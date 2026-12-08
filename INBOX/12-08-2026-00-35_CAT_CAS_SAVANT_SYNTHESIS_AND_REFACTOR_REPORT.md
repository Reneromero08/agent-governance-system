---
uuid: 4f9c2e71-6b38-4d1a-9e52-8c7b14a3f209
title: "THOUGHT/LAB & CAT_CAS Whole-Lab Synthesis, Hidden Connections, and Compounding Refactor Plan"
section: report
bucket: reports
author: Antigravity + SubQ Savant 1.4
priority: High
created: 2026-12-08 00:35
modified: 2026-12-08 00:35
status: Pending Review
summary: "Post-merge whole-lab audit and SubQ Savant 1.4 4M-context synthesis (3.55M input tokens, 49K reasoning, 24.9K output, $0.39) across CAT_CAS and all 10 sibling THOUGHT/LAB projects, capturing 14 cross-lab hidden connections, a 5-class knowledge status ledger, 24 map-rot contradictions, a flattened Layer-0 architecture, a 29-pass Layer-1/2 queue, and a 3-tier Savant + Coordinator + DeepSeek-Flash swarm execution strategy."
tags:
- cat-cas
- lab-refactor
- subq-savant
- synthesis
- architecture
- swarm
---
<!-- CONTENT_HASH: 7d11f81a20435a9893466a2ca5e0aba280152fec4eae668f1ea8613d89026b7c -->

# THOUGHT/LAB & CAT_CAS Whole-Lab Synthesis, Hidden Connections, and Compounding Refactor Plan

## 1. Executive Summary

Following the branch consolidation onto `main` (`464d4105`), we audited the entire `THOUGHT/LAB/` research tree (`CAT_CAS` + 10 sibling projects) with exact `o200k_base` token measurements, built a deterministic whole-lab cartographer (`THOUGHT/LAB/CAT_CAS/SAVANT_PACK/build_brain_pack.py`), and ran **Pass 1** on **SubQ Savant 1.4 (`subq/subq-savant-1.4`)** via `opencode` (`ses_dab8a85e6ffefwJL9t0C9kdSQG`).

- **Why a "Brain-First" pack worked:** Out of `700.7 MB` (`~266M` tokens) in `CAT_CAS`, `93%+` is raw numeric dumps (`.tsv`/`.json`), archives of `.tsv` dumps (`313.6 MB`), byte-identical `source_snapshot/` copies, and Lean proof bodies (`22.03M` tokens across `273` `.lean` files). Stripping **only** non-idea bulk while preserving **100% of unique `.md` prose** (including `deprecated/`, `archive/`, and `_scratch/`), all Lean 4 theorem signatures, and orphan/archived code docstrings compressed the entire lab's intellectual surface into **`PACK_BRAIN.md` (`12.37 MB`, `3,429,754` `o200k_base` tokens)**.
- **Pass 1 SubQ Savant Telemetry:** `3,547,372` input tokens (calibrated `1.047x` vs `o200k_base`), `49,122` reasoning tokens, `24,879` output tokens, **`$0.3917`** total cost.
- **Full Raw Synthesis Artifact:** `THOUGHT/LAB/CAT_CAS/SAVANT_PACK/_generated/SAVANT_PASS1_SYNTHESIS.md` (gitignored, regenerable).

### Key Post-Merge Footprint (`THOUGHT/LAB/CAT_CAS/`)

| Bucket | Class | Files | Disk | Tokens (`o200k_base`) | Disposition |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Fat | `archived_or_scratch` (mostly `.tsv` dumps + 15x duplicate `relation_spatial_target.py`) | 549 | 324.6 MB | ~125.1M | Strip dumps/dupes; **keep** 57 `.md` + unique code ideas |
| Fat | `data_dump` (`.tsv`, `.json`, `.jsonl`, `.log`, `.sha256`) | 2,832 | 248.4 MB | ~99.1M | Separate into `data/` / `runs/` |
| Index | `lean_proof` (`.lean` in `neon_catalytic_phase_frontier`, `2,163` theorems) | 273 | 49.8 MB | 22.03M | Index theorem signatures (~70K tokens) |
| Scaffold | `code_scaffold` (`qualify_*.sh`, `*_oracle.py`, `*_reference.*`) | 542 | 8.0 MB | 2.01M | Isolate from authored source during L2 |
| Meat | `code_core` (`.py`, `.c`, `.h`, `.cpp`, `.rs`, `.sh`) | 2,288 | 41.5 MB | 11.17M | Refactor via L1/L2 targeted passes |
| Meat | `doc` (`.md`, `.txt`, `.rst`, `.tex`) | 2,401 | 14.2 MB | 4.08M | Synthesized in Pass 1 (`PACK_BRAIN.md`) |

---

## 2. Top 14 Hidden Cross-Lab Connections & Dormant Gold (Savant §1)

*Prefix convention:* `F = CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate`

1. **`FORMULA/v2_3` Prime Rule & Blind Verifier → `CAT_CAS` Non-Collapse Doctrine:** `FORMULA/v2_3` formalizes no-code-reuse blind verification, append-only preregistration, MIN status aggregation, and frozen positive (`Q25`) / negative (`Q49`) controls. Adopt `FORMULA/v2_3/_meta/VERDICT_SCHEMA.md` inside `CAT_CAS` and calibrate against `Q25`/`Q49`.
2. **`50_7` Entropy Budget (`n_eff = 1/Var(mean)`) → `50_5_9`/`50_5_10` Basin "Top Rates":** Recomputing AR(1) effective sample size `n_eff` and `eps` on correlated basin windows converts raw repeat counts into honest detection statistics.
3. **`HOLO_WEIGHTS` KV-Cache Per-Head vs. Full-Space PCA → `50_7` E11 Per-Relation Entropy Additivity:** Independent attention channels do not pool capacity (`V` needs ~400 dims for 80% signal) — an empirical ML shadow of E11's channel additivity law.
4. **`HOLO_WEIGHTS` MLP 90% Near-Full-Rank Wall → `49_the_decoder` / `ORDER_IS_NOT_AN_EIGENVALUE.md`:** Irreversible low-rank truncation collapse appears identically in MLP weights and group-theoretic decoding.
5. **`50_6` `TERMINUS.md` → `HOLO/docs/CAT_CAS_INTEGRATION_DOSSIER.md`:** The HOLO dossier predates Phase 6 closure and still assumes the phase cavity replaces Phase-Adapter training; `TERMINUS.md` shows public even data yields the fold answer for free while orientation quadrature is machine-zero (`FAIL_CHANCE`).
6. **Duplicated Zero-Mathlib Lean Passive-Register Library → `_lib/lean/`:** Identical `CRing`, `Mat`, `PolyN`, `FinSum`, and `AxiomAudit` modules are duplicated across `CatalyticT1`, `CatalyticNC`, and `constraint_relational_trace_v1`; moreover, N11's `D_nc^pass(t) = t - 1` directly constrains the passive register model used by `constraint_relational_trace_v1`.
7. **`EIGEN_BUDDY/distill` Failed Forward-Only Training → `n11_door_b_noncommutative` Passive-Register Barrier:** Six forward-only Hebbian training methods stall at CE `12.42` — potentially a direct empirical instance of the `t`-access passive degree ceiling `D_nc^pass(t) = t - 1`.
8. **`ORACLE` Engines → `50_6/03_nonhermitian_sensors`:** `ORACLE` imports `CAT_CAS` modules directly; pointing its 1D engine at the `50.14` construction tests whether it reproduces the six-sensor `FAIL_CHANCE` under the hardened no-smuggle gate.
9. **Phase-QEMU V13 vs. V14 Version Disagreement:** Audio `V13` is the highest compiled hardware-absence gate, while neon `V14` is superseded/archived — unify under `PHASE_QEMU_REGISTRY.json`.
10. **Two Colliding "Q51"s:** `FORMULA-Q51` (complex-plane phase recovery) and `MODELTESTS-Q51` (invalidated complex-semiotic embedding claim) share the bare ID `Q51`; namespace both.
11. **`COMMONSENSE/META_LOGIC.md` (§4B AGM Belief Revision) → `CAT_CAS` Claim Retraction Engine:** Entrenchment ordering and partial-meet contraction match the 27-claim retraction hierarchy in `ROADMAP_3_VERIFIED.md`.
12. **`TURBO_SWARM` Directive/Receipt Schema (§9.5) → `phase6b6` Gate A/B/C Authority Packets:** Identical one-shot, receipt-bearing, fail-closed authority architecture across agent swarms and hardware campaigns.
13. **Reconciling Opposite Archival Rules (`FORMULA/v2_3` vs. `CAT_CAS`):** `v2_3` bans *evidence* reuse (bug contamination); `CAT_CAS` preserves *ideas* in deprecated dirs. Add a `SALVAGE.md` per deprecated dir tagging `IDEA_GOLD_REIMPLEMENT` vs. `EVIDENCE_INVALID_DO_NOT_CITE`.
14. **`HOLO_WEIGHTS/native/*` Hash Duplication:** Almost all files under `HOLO_WEIGHTS/native/{phase_frontier,f17_frontier}` are copies of `F/cat_cas_phase_frontier`; replace with a canonical pointer manifest.

---

## 3. Root Causes of Map-Rot & Wasted Tokens (Savant §3, 24 Findings)

Key contradictions currently causing fresh agents to waste tokens or repeat closed work:
- **Five overlapping front doors** (`THREE_WALLS_INDEX.md`, `RESEARCH_INDEX.md`, `CONSOLIDATION_MAP.md`, `docs/MAP.md`, `docs/INDEX.md`, `README.md`), including stale 4-branch descriptions post-merge.
- **Five competing claim ledgers** (`ROADMAP_3.md` vs. canonical `ROADMAP_3_VERIFIED.md` vs. `archive/ROADMAP*.md` vs. `ROADMAP_DONE.md`).
- **Duplicate `SMALL_WALL_STATE.md`** (`live_small_wall/` vs. `50_7/goals/`).
- **Direct boolean contradiction on Phase 6B.6 entry:** `PHASE6_NAVIGATION.md` (`phase6b6_entered: false`) vs. `PHASE6_ROADMAP.md` (`true`).
- **Policy conflict:** `CAT_CAS/AGENTS.md` §0.3 forbids QEMU while `DIRECTION_LOCK.md` makes QEMU the primary hardware stack.
- **Unresolved historical overclaims & split verdicts:** `MODEL_TESTS/kimi-K2.5/q51` has 7 conflicting verdicts; `FORMULA_FINAL_REPORT.md` conflicts with `v2_3/V2_2_RECONCILIATION.md`; `HOLO` mixes U-level (`0.89`) and W-level (`0.34–0.57`) compression numbers; `n9a_gen5_sat_frontier` still reads "beats Kissat" despite `n10_t0` retiring it (`21/50` vs. `31/50`).
- **Pre-move stale paths:** Many reports still reference `CAT_CAS/50_phase_bm_cpu/`, `3_physics_complexity/07_quantum_simulator`, or `46_phase_bio`.

---

## 4. Compounding Layer-0 Target Architecture (Savant §4 + Safety Refinements)

Flatten the 9-deep `7_decoder/50_phase_bm_cpu/...` tree into shallow role-first peers — keeping **`dormant_gold/`** as a first-class top-level directory (never buried inside `archive/`):

```text
THOUGHT/LAB/CAT_CAS/
  MISSION.md
  LAB_MAP.md                  # Generated 1-page boot map (<1,500 tokens)
  _control/                   # Canon manifest, claim_ledger (ROADMAP_3_VERIFIED), lessons, MOVE_LEDGER, path_aliases
  _lib/                       # Shared Python / Lean / C / QEMU / evidence primitives
  _schemas/                   # .holo, verdict, claim-ledger, run-manifest schemas
  tools/                      # KEPT IN PLACE (preserves root .githooks/pre-commit lab_gate.py contract)
  active/
    c_wall_0_dihedral/        # 50_7_wall_and_dynamics_audit + 50_5_10_encoding_wall
    c_wall_2_multitape/       # moonshot_core/ (C-Wall 0..4 search tree & immutable harness)
    small_wall_phase6/        # holo_runtime_v2, combined_observability, gate_r, phase6b6 authority
    external_frontiers/       # 8_external_frontiers (51-63)
    p_vs_np_constraint_trace/ # constraint_relational_trace_v1
  dormant_gold/               # First-class peer: audio_phase_lane, physical_phase_carrier_p0,
                              # pmu_carrier_tomography, cross_substrate_transfer, jacobian_holonomy_bridge,
                              # class_b_pdn_screen, k10_voltage_tape, agesa_firmware, boundary_program (50_5_1..9)
  primitives/                 # p01_catalytic_tape (50_3/50_3b), p02_phase_algebra (cat_cas_phase_frontier),
                              # p03_holo_runtime (holo_runtime + 50_4), p03_qemu_phase_devices (V0..V13)
  baselines/                  # b07_decoder_49, b08_phase_bm_reference (50_6 01-13 + TERMINUS),
                              # b09_catalytic_register_records (n1..n44 2,163 Lean theorems)
  archive/                    # a01_deprecated_claims, a02_superseded_reports,
                              # a03_retired_frontiers (V14, GEN5/ZK killtest, phenom_phase_network)
  data/                       # Gitignored large artifacts + STORAGE.md
  runs/                       # Generated evidence
```

### Hard Guardrails & Phased Layer-0 Split
- **Pinned `NO MOVE` External Contracts (Immutable):**
  - `THOUGHT/LAB/CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b/`
  - `THOUGHT/LAB/CAT_CAS/4_holographic/33_mera_compression/_analytic_merged.holo`
  - All 10 sibling `THOUGHT/LAB/*` project roots stay in place at Layer 0.
- **Keep `CAT_CAS/tools/` at `CAT_CAS/tools/`** (engineering refinement over Savant's `_tools/` suggestion) so root `.githooks/pre-commit` needs zero main-scope edits during Layer 0.
- **Phase 0A (High-ROI Core Flatten):** Freeze `MOVE_LEDGER.json`, flatten `7_decoder/50_phase_bm_cpu/...`, `8_external_frontiers/`, and `docs/REPORTS/` via pure `git mv` (zero deletions), emit `path_aliases.json`, update `tools/{lab_gate,moonshot_lint,frame_lint}.py`, `control/capability_graph.json`, `THREE_WALLS_INDEX.md`, `AGENTS.md`, and publish auto-generated `LAB_MAP.md`.
- **Phase 0B (Optional):** Decide whether already-shallow tracks `1_foundations..6_frontier_phases` relocate to `baselines/b01..b06` (minus the two pinned islands) or stay put.

---

## 5. Compounding Layer-1 & Layer-2 Execution Queue (29 Passes, Savant §5)

- **Layer 1 (`L1-00`–`L1-08`, `40K–600K` tokens each) — Shared Primitives into `_lib/`:**
  - `L1-00`: Verification protocol calibration (`FORMULA/v2_3` `VERDICT_SCHEMA.md` + `Q25`/`Q49` controls)
  - `L1-01`: Python primitives dedupe (`catalytic_tape.py`, `paths.py`, `reversible_cpu.py`)
  - `L1-02`: Shared zero-Mathlib Lean library (`_lib/lean/{CRing,Mat,PolyN,FinSum,AxiomAudit}`)
  - `L1-03`: C timing/lock-in harness (`_lib/c/timing/`)
  - `L1-04`: Unified `no_smuggle_gate.py`
  - `L1-05`: Unified evidence custody (`_lib/evidence/`)
  - `L1-06`: Unified QEMU phase device (`_lib/qemu/phase_tape.c` + `modes.json`)
  - `L1-07`: Parameterized audio dual-lane harness (`_lib/audio/dual_lane.c`)
  - `L1-08`: `.holo` schema v1.4.0 unification (`_schemas/HOLO_FORMAT.md`)
- **Layer 2 (`L2-01`–`L2-20`, `200K–800K` tokens each) — Giant-Folder Partitions:**
  - `L2-01..L2-04`: Partition `cat_cas_phase_frontier` (1,020 flat files) into `algebraic/`, `catvm/`, `growing_rotor/`+`finite_field/`, `continuous/`
  - `L2-05..L2-06`: Separate Family 10h `official/` vs. 52 `screens/` (tag `claim: NONE`, split `runs/` to `data/`)
  - `L2-07..L2-10`: Index Neon `n7..n14`, `n15..n24`, `n25..n34`, `n35..n44` (`records_*.json`)
  - `L2-11..L2-12`: Partition audio lane + V14 retirement
  - `L2-13..L2-16`: Partition Wall Audit `E1..E235` into `00_99`, `100_149`, `150_199`, `200_235`
  - `L2-17..L2-20`: Archive old reports, consolidate `MODEL_TESTS/q51`, tier `FORMULA/v1/questions/`, hash-dedupe `HOLO_WEIGHTS/native/`.

---

## 6. Three-Tier Execution Strategy: Savant + Lead Coordinator + DeepSeek-Flash Swarm

Yes — we can leverage a **DeepSeek-Flash swarm in `opencode`** (`deepseek/deepseek-flash`, `opencode-go/deepseek-v4.1-flash`, or `opencode/deepseek-v4.1-flash-free`) for high-throughput manual labor, **strictly partitioned under a 3-tier division of labor**:

| Tier | Agent / Model | Role | Must NEVER Do |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Architect)** | **SubQ Savant 1.4** (`subq/subq-savant-1.4`, 4M) | Whole-lab synthesis, cross-track connections, architectural blueprints (1–4 calls total) | Bulk mechanical edits, git ops |
| **Tier 2 (Lead & Gatekeeper)** | **Antigravity** (this session) | Deterministic `git mv` Layer-0 moves, `MOVE_LEDGER.json`, `path_aliases.json`, gate/hook updates (`lab_gate.py`, `moonshot_lint.py`), swarm dispatch, verification, clean `LAB_PAYLOAD` commits | — |
| **Tier 3 (Parallel Labor Swarm)** | **DeepSeek-Flash Swarm** (`opencode run -m deepseek/deepseek-flash` or `opencode/deepseek-v4.1-flash-free`) | Parallel disjoint L1/L2 grunt work: indexing `n7..n44` (4 workers), classifying `cat_cas_phase_frontier` families (4 workers), tagging 52 `family10h_*` summaries, indexing `E1..E235` (4 workers), auditing `FORMULA/v1` (4 workers), writing `SALVAGE.md`/`VERDICT_HISTORY.md`/`STATUS.md`, drafting isolated `_lib/` extractions in worktrees | Concurrent `git mv`/`git commit` in one worktree, editing shared gates/linters, touching pinned `NO MOVE` islands |

### Swarm Safety Rules
1. **Layer 0 runs sequentially via deterministic Python + `git mv` (Tier 2 only)** — avoids `.git/index.lock` collisions and eliminates hallucinated moves.
2. **Disjoint Write Contracts (Pattern A — Zero Merge Conflicts):** For L2 indexing, `SALVAGE.md`, `VERDICT_HISTORY.md`, and `records_*.json`, each Flash worker gets read-only access to its own directory slice and writes **one dedicated output file**; Tier 2 validates schemas/hashes and commits.
3. **Isolated Worktrees for Code Refactors (Pattern B):** For `L1-01..L1-08` code extractions, each Flash worker runs in its own isolated worktree (`opencode run -w` or git worktree), must pass its pass-specific gate (`pytest`, `lake build`, `qtest`), and Tier 2 reviews and integrates sequentially.

---

## 7. Verification & Commit Hygiene Notes
- This report lives under `INBOX/` (main-scope path) and must be committed separately from `THOUGHT/LAB/` `LAB_PAYLOAD` commits per `THOUGHT/LAB/LAB_CONTRACT.md`.
- `THOUGHT/LAB/CAT_CAS/SAVANT_PACK/` scripts pass `tools/lab_gate.py` and are 100% ASCII-clean; generated packs (`SAVANT_PACK/_generated/`) are gitignored.
