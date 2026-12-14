> **Note (`SUPERSEDED_BY_LAB_INDEX`):** Historical research index. See `THOUGHT/LAB/LAB_INDEX.md` (auto-generated from live `PROJECT_CARD.json` manifests) for the canonical 5-door lab map.

# Research Index

**Updated:** 2026-12-08 (Post-Merge & Layer-0A/Wave-2 Refactor)
**Purpose:** one-read orientation across all `THOUGHT/LAB/` projects on unified `main`.
**Authority:** navigation only. This file promotes no claim and changes no claim ceiling.
**Source of truth:** `THOUGHT/LAB/CAT_CAS/LAB_MAP.md` (auto-generated 1-page boot map), `THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md` (active `C-Wall 0..4`), `THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md` (search tree), and `THOUGHT/LAB/CONSOLIDATION_MAP.md` (historical branch provenance).

---

## 0. TL;DR

```text
Master Boot Map:     THOUGHT/LAB/CAT_CAS/LAB_MAP.md (auto-generated)
Active Walls:        THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md (C-Wall 0..4)
Active Search Tree:  THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md
Core Harness:        THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py
Experiment Ledger:   THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md (auto-generated)
Historical Lineage:  THOUGHT/LAB/CAT_CAS/CHANGELOG.md + THOUGHT/LAB/CONSOLIDATION_MAP.md
```

All four historical branches (`main`, `lab/consolidated`, `neon/catalytic-phase-frontier`, and `governance/cat-cas-gates`) are now **merged into `main`**, and `THOUGHT/LAB/CAT_CAS/` has been flattened into shallow role-first directories (`active/`, `dormant_gold/`, `primitives/`, `baselines/`, `archive/`, `control/`). Do not search for separate dormant branches.

---

## 1. Active Complexity Walls (`C-Wall 0..4`)

All active open research lives inside `THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md` and `neon_catalytic_phase_frontier/moonshot_core/TREE_LEDGER.md`:
- `C-Wall 0`: Dihedral HSP / Lattice (beat Kuperberg `2^{O(sqrt n)}` / Regev 1-bit-LWE)
- `C-Wall 1`: Wigderson 1992 (`[BBRS98]` directed `STCONN` in `O(n^{1 - eps})` space & `poly(n)` time)
- `C-Wall 2`: Multitape `DTIME(T) <= DSPACE(T^{1/2 - eps})` (break `S_cat * S_clean = T` past Williams `O(sqrt(T log T))`)
- `C-Wall 3`: Adaptive / Non-Oblivious Catalysis (`NC^2 <= CL` & `TreeEval in L`)
- `C-Wall 4`: Weak ETH (`2^{O(n^{1 - eps})}` SAT past `1 / sqrt(log n)`)

*(Historical physical-hardware and QEMU V13/M272 tracks are off the critical path per `THOUGHT/LAB/CAT_CAS/DIRECTION_LOCK.md` and archived on `lab/consolidated`.)*

---

## 2. Historical Physical Machine Plan (`lab/consolidated`, Off Critical Path)

Three documents define the intended machine. They are now available directly on **`lab/consolidated`** (consolidated from `codex/audio-frequency-wave-substrate`):

| File | Role |
|---|---|
| `THOUGHT/LAB/CAT_CAS/.../audio_frequency_wave_substrate/SILICON_PHONONIC_TARGET.md` | **The intended dense carrier.** Silicon MEMS / phononic-crystal / optomechanical resonators. Phase on `S^1` is the primitive. S0→S9 ladder. Status: `ACTIVE_ARCHITECTURE_TARGET__NO_PHYSICAL_CLAIM` |
| `THOUGHT/LAB/CAT_CAS/.../audio_frequency_wave_substrate/AUDIO_SIDE_QUEST_ROADMAP.md` | Development scale. Slow oscillators establish operator contracts; transpose to silicon later |
| `THOUGHT/LAB/CAT_CAS/.../phase_qemu_v13_hardware_adapter_gate/PHASE_QEMU_V13_HARDWARE_ADAPTER_GATE_FINDINGS.md` | Compiled-device promotion boundary and claim ceiling |

**Silicon ladder (S0–S9):** software phase operator → bench oscillator → one addressable mode → two coupled modes → programmable coupling → persistent memory → invariant latch + reverse → physical restoration under controls → 0/π Ising projection → scaled fabric.
Each rung is separate. No software or audio result transfers a physical claim.

**QEMU promotion ladder:** V0–V1 compiled devices → V2–V10 mechanism search (can nominate, cannot promote) → V11 compiled PCI device with common backend → V12 async adapter lifecycle → V13 offline selector + evidence plumbing.

**V13 pre-enrollment (2026-08-09):** real deterministic CBOR + Ed25519 COSE_Sign1, signed manifest inventory, locked statistical plan. Software conformance only — no TLS, no TPM, no physical sample, `NO_RESTORATION_CLAIM`.

---

## 3. Where Everything Lives Now (`lab/consolidated` + Active Branches)

Full provenance table and exact commit SHAs live in `THOUGHT/LAB/CONSOLIDATION_MAP.md`.

### Primary 4-Branch Layout (AGS)

| Branch | Role | Status |
|---|---|---|
| `main` | Canonical AGS governance & baseline | Untouched until integration |
| **`lab/consolidated`** | **All finished / dormant research tracks in one searchable branch** | Consolidated 2026-12-03 |
| `neon/catalytic-phase-frontier` | Active Neon C / Phase-QEMU V14 / N7 3-SAT work (`../agent-governance-system-neon`) | **Active** — hands-off |
| `governance/cat-cas-gates` | Merged root-level `.githooks/pre-commit` (`lab_scope` + `lab_gate`), CAT_CAS CI workflows, and `CHANGELOG.md` | Ready for `main` |

### Topic / Old-Branch Lookup Table

| If You Are Looking For (or Old Branch Name) | Exact Location |
|---|---|
| **Audio / CATVM / Silicon Phononic / QEMU V0–V13 / F17 / Waveform Ising** (`codex/audio-frequency-wave-substrate`, `audio-clean-rewrite`, `gate/m133`–`m144`, `work/audio-catalytic-waveform-ising-*`) | `lab/consolidated` → `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/` |
| **Family 10h Tomography & Cross-Substrate Transfer** (`codex/family10h-tomography-repair`) | `lab/consolidated` → `.../live_small_wall/carrier_state_tomography/` and `.../live_small_wall/cross_substrate_transfer/` |
| **Family 10h Holonomy Integration & I1–I2G** (`codex/family10h-holonomy-integration-v1`) | `lab/consolidated` → `.../carrier_state_tomography/family10h_holonomy_integration_v1/` and `THOUGHT/LAB/CAT_CAS/tests/family10h_holonomy_integration/` |
| **HOLO_WEIGHTS MoE Program (closed)** (`codex/holo-weights-continuation`) | `lab/consolidated` → `THOUGHT/LAB/HOLO_WEIGHTS/` *(trained `.holo`/`.pt` models archived at `/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/01_AGS_ARCHIVE/01_FULL_REPO_BACKUPS/2026-12-03_worktree_consolidation/holo-weights_output/`)* |
| **External Frontiers — Exp 51 (Poseidon ZeroClosure)** (`codex/external-frontiers-infinite-compute`) | `lab/consolidated` → `THOUGHT/LAB/CAT_CAS/8_external_frontiers/51_poseidon_cryptanalysis/` |
| **External Frontiers — Exp 60 (Catalytic Crypto Bootstrap & External Prizes)** (`backup/local-main-exp60-022f373e`) | `lab/consolidated` → `THOUGHT/LAB/CAT_CAS/8_external_frontiers/60_catalytic_crypto_bootstrap/` and `EXTERNAL_PRIZES.md` |
| **Constraint Relational Trace / Hybrid Event Proof Campaign** (`origin/codex/constraint-relational-trace-proof-campaign`) | `lab/consolidated` → `.../14_noncollapse_frontier/constraint_relational_trace_v1/` and `THOUGHT/LAB/CAT_CAS/tests/constraint_relational_trace/` |
| **Neon Phase Frontier (N1–N7, QEMU V14)** | Active branch `neon/catalytic-phase-frontier` → `.../audio_frequency_wave_substrate/neon_catalytic_phase_frontier/` |
| **Quantum Universal Verification & E1–E235 Wall Audit** (`codex/catalytic-quantum-universal-verification`, refactored from `9_claim_audit/`) | `lab/consolidated` → `THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator/` and `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/` *(binaries archived on Seagate)* |

---

## 4. P=NP theory lane — precise status

**Strongest "yes" evidence:** `.../43_phase_math/43_5_p_vs_np/REPORT_P_VS_NP.md` — claims P≠NP on irreversible substrates (N×N failure) and P=NP on Zero-Landauer CTC substrates (temporal bootstrap, 33.5M:1 at N=32).

**Its own auditor:** `.../docs/REPORTS/VIOLATIONS/PHASE_45_ISOMORPHISM_AUDIT.md` grades 45.5 `VALID procedure, LOOSE claim` — "retrocausal verification, not retrocausal solving… dual answer, not a proof."

**The conditional chain (`constraint_relational_trace_v1/`, now on `lab/consolidated`):**
- `THEOREM_CET_IMPLIES_P_EQUALS_NP.md` → `P = NP: NOT PROVEN`
- `THEOREM_FLOW_DEADLINE_IMPLIES_P_EQUALS_NP.md` → `P_EQUALS_NP_NOT_PROVEN`
- `REPORT.md` → claim ceiling `CET_NATIVE_OPERATOR_NOT_ESTABLISHED`

**Main-branch boundary:** `jacobian_holonomy_small_wall_bridge_v1/CLAIM_BOUNDARY.md` lists `P_EQUALS_NP` under "Exact non-results" and "Forbidden result classes"; only T6 could support it, and T6 is not established.

**Verdict:** conditional implication established; native operator not. Consistent with "the algorithm is dead" — the substrate mechanism is the whole missing step.

---

## 5. Neo3000

**Location:** `/run/media/reneshizzle/860_1/CCC 2.0/AI/Neo3000`
**Branch:** `codex/catalytic-frontier` (HEAD `7e13c55`, 2026-08-07)

**Control files:**
- `lab/GOAL.md` — active north star; unbounded catalytic inference
- `lab/CHECKPOINT.md` — current physical boundary and result history
- `lab/CATALYTIC_INFERENCE_NORTH_STAR.md` — mechanism synthesis
- `CATALYTIC.md`, `ROADMAP.md`, `TASKS.md` — background

**Established:** query-separated carriers (0104/0105), semantic carrier necessity (0106/0110), bit-exact restoration, bounded compute advantage (0083: 53× prompt; 0085: 6.14× handoff).
**Not established:** inference-bearing recurrence, fresh-compute advantage, unbounded bridge. Experiments 0140–0163 rejected. `neo-exp-0164` frozen, unrun.

---

## 6. Peripheral labs (non-binding unless explicitly invoked)

See the [Lab archive guide](_archive/README.md) for dated research snapshots, verification and selective recovery.

Under `THOUGHT/LAB/`: five research doors — `CAT_CAS` (P1), `ORACLE` (P1), `FORMULA` (P2: `active/v2_3`, `baselines/`, `archive/`, `data/`), `EIGEN_HOLO` (P3: `eigen_buddy/`, `holo/`), `AGENTS` (P4: `cat_chat/`, `commonsense/`, `feral_resident/`, `market_bot/`, `model_tests/`, `turbo_swarm/`), plus shared `_lib/`, `_schemas/`, and `_archive/` (former `THOUGHT/DEPRECATED/` projects 100% absorbed and retired).
CAT_CAS frontier lore lives in `docs/INDEX.md`, `docs/MAP.md`, `MISSION.md`, `MASTER_REPORT.md`, `MANIFESTO.md`, `CAT_CAS_OS.md`.

---

## 7. Archives and snapshots — do not treat as active

In `/run/media/reneshizzle/860_1/CCC 2.0/AI/`:

| Folder | Classification |
|---|---|
| `Neo3000-candidate`, `Neo3000-catalytic-frontier` | Detached Windows-era snapshots of Neo3000 |
| `R-E` | **Separate RE workspace** (active 2026-11-15, Flare-On / bench cases). Not part of this research |
| `MuScriptor`, `devspace`, `Local`, `Tasks` | Unrelated tooling / media |

*(Orphaned Windows-era AGS snapshots `AGS-pr49-audit-0f5fffa` and `agent-governance-system-audio-catalytic-ising` were verified redundant and removed on 2026-12-03.)*

---

## 8. Journal (outside both repos)

`/home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Journal/`

| File | Role |
|---|---|
| `2026-05-21 Catalytic Time.md` | Originary eureka: black holes, temporal bootstrap, Hawking Decompressor |
| `2026-05-23 Model Trajectories.md` | Model behavior notes |
| `2026-06-03 CAT_CAS Compression.md` | Compression / catalytic hash |
| `2026-06-17 The Wall Map.md` | The ontological map: polytope primary, catalysis universal, projections of one object |

These are exploration-mode artifacts. Not proof documents.

---

## 9. Claim ceilings — quick reference

| Statement | Ceiling |
|---|---|
| Small Wall crossed | `NOT_PROMOTED` |
| Native CET operator | `NOT_ESTABLISHED` |
| P=NP (any model) | `NOT_PROVEN` |
| Physical carrier sample | `NONE` |
| V13 hardware session | `HARDWARE_ABSENT_PROTOCOL_CONFORMANCE_ONLY` |
| M257 escape | `NONE` |
| Neo3000 unbounded bridge | `NOT_ESTABLISHED` |

---

## 10. How to resume

1. Start from `THOUGHT/LAB/CONSOLIDATION_MAP.md` (on `lab/consolidated`) to jump directly to any consolidated track.
2. For active research, work inside `neon/catalytic-phase-frontier` (`../agent-governance-system-neon`) or `codex/catalytic-quantum-universal-verification` (`../agent-governance-system-catalytic-quantum-universal-verification`).
3. For the physical hardware gate, read `SMALL_WALL_STATE.md`, `AUTONOMOUS_LANE_STATE.json`, and the V13 findings (§2) — next gate is **user authorization** for M272 device enrollment + blinded dual-rail campaign.
4. If working on inference instead, use Neo3000 `lab/GOAL.md` and `neo-exp-0164`.
