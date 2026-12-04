# Research Index

**Updated:** 2026-12-03 (originally generated 2026-11-21)
**Purpose:** one-read orientation across all active, consolidated, and archived research.
**Authority:** navigation only. This file promotes no claim and changes no claim ceiling.
**Source of truth:** the named state files below and `THOUGHT/LAB/CONSOLIDATION_MAP.md`, not this index.

---

## 0. TL;DR

```
The map is proved. The compiled device is proved. The evidence plumbing is proved.
Stopped at ONE gate: physical authorization (M272).
```

There are **two active repos** (AGS + Neo3000), **four top-level AGS branches** (down from 27), **one wall**, and a single consolidation map (`THOUGHT/LAB/CONSOLIDATION_MAP.md`).
All finished and dormant AGS research tracks are now consolidated on **`lab/consolidated`** so agents can locate any track directly by folder without hunting across old branches.

---

## 1. The wall — the only thing that matters

**Where the live wall state lives:**
`THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/SMALL_WALL_STATE.md`
(main checkout — dated 2026-07-17; see `audio_frequency_wave_substrate/` on `lab/consolidated` for the later 2026-08-09 audio/QEMU V13 state, and `neon/catalytic-phase-frontier` for active Neon work)

**Current phase token:**
```
GAIN_COVARIANT_FINAL_CONFIRMATION_PACKAGE_RETIRED
  __QUERY_SEPARATED_IDENTIFIABILITY_NOT_RESOLVED
  __FAMILY10H_CARRIER_TOMOGRAPHY_PACKAGE_BLOCKED
SMALL_WALL_CROSSED_NOT_PROMOTED
```

**The wall changed shape over time:**

| Era | Wall | Fate |
|---|---|---|
| PMU / Family 10h | Can a fold-odd carrier be seen on the Phenom II X6? | ~12 carrier families killed; authorization withheld |
| Identifiability | Can a relational state be distinguished from a source-authored answer cache? | Finite-query equivalence theorem says no under current access model; architecture `BLOCKED` by 5 reviewers |
| QEMU promotion | Can a physically authenticated sample pass a compiled device boundary? | Compiled half done; physical half blocked |

**The exact next gate (verbatim):**
```
USER_AUTHORIZED_PINNED_DEVICE_ENROLLMENT_FOLLOWED_BY_A_PREREGISTERED_BLINDED_DUAL_RAIL_DISPERSIVE_CAPTURE_CAMPAIGN_WITH_DEVICE_SIGNED_RAW_MANIFESTS_INDEPENDENT_MEASUREMENT_AND_FAMILYWISE_STATISTICAL_VALIDATION_BEHIND_THE_COMMON_PHASE_QEMU_BACKEND
```

**Ongoing guardrail — M257:**
```
EQUAL_ACCESS_EXACT_DETERMINISTIC_SOFTWARE_FORWARD_SHADOW_MUST_NOT_BE_COUNTED_AS_A_PHASE_RESOURCE
```

---

## 2. Physical machine plan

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
| **HOLO_WEIGHTS MoE Program (closed)** (`codex/holo-weights-continuation`) | `lab/consolidated` → `THOUGHT/LAB/HOLO_WEIGHTS/` *(trained `.holo`/`.pt` models archived at `/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/AI/Archive/AGS/2026-12-03_worktree_consolidation/holo-weights_output/`)* |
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

Under `THOUGHT/LAB/`: `FORMULA` (v0–v4), `HOLO`, `HOLO_WEIGHTS`, `EIGEN_BUDDY`, `MODEL_TESTS`, `ORACLE`, `SYSTEM_EVOLUTION`, `TURBO_SWARM`, `COMMONSENSE`.
Under `THOUGHT/DEPRECATED/`: CAT_CHAT, COMPRESSION, EIGEN_ALIGNMENT, FERAL_RESIDENT, LIL_Q, TINY_COMPRESS, VECTOR_ELO.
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
