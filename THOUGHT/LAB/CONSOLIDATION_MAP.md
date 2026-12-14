> **Note (`SUPERSEDED_BY_LAB_INDEX`):** Historical pre-refactor consolidation map. See `THOUGHT/LAB/LAB_INDEX.md` (auto-generated) and `THOUGHT/LAB/_refactor/ABSORPTION_LEDGER.json` for the live 5-door lab layout.

# Lab Consolidation Map (`lab/consolidated`)

**Created:** 2026-12-03
**Branch:** `lab/consolidated` (branched cleanly off `main` at `19afc968f`)
**Purpose:** Single-branch, agent-searchable home for all finished and dormant AGS Lab research tracks so agents can find any project by topic or old branch name without hunting across 27 branches.
**Authority:** Navigation and provenance only. This document promotes no claim and changes no claim ceiling.

---

## 1. The 4-Branch Layout

| Branch | Role | Touch Status |
| :--- | :--- | :--- |
| `main` | Canonical governance & baseline | Untouched until ready to integrate |
| `lab/consolidated` | **All finished / dormant Lab research in one place** (this branch) | Ready for inspection & search |
| `neon/catalytic-phase-frontier` | Active Neon C / Phase-QEMU V14 / N7 3-SAT frontier (`../agent-governance-system-neon`) | Active — hands-off |
| `governance/cat-cas-gates` | Merged root-level `.githooks/pre-commit` (`lab_scope.py` + `lab_gate.py`), CAT_CAS CI workflows, and `CHANGELOG.md` off `main` | Ready to merge into `main` |

---

## 2. Quick Lookup: "Where Did That Work Go?"

If the user mentions any of these topics or old branch names, look at the exact path below on `lab/consolidated` (or the noted active branch):

| If You Hear / Old Branch Name | Where It Lives Now |
| :--- | :--- |
| **Audio branch / CATVM / Silicon Phononic Target / Phase-QEMU V0–V13 / F17 / Waveform Ising** (`codex/audio-frequency-wave-substrate`, `audio-clean-rewrite`, `gate/m133`–`m144`, `work/audio-catalytic-waveform-ising-*`) | `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/` |
| **Family 10h Tomography Repair / Odd Lifecycle Probe** (`codex/family10h-tomography-repair`) | `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/carrier_state_tomography/` |
| **Cross-Substrate Transfer / CATVM Independent Verifiers** (`codex/family10h-tomography-repair`) | `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/cross_substrate_transfer/` |
| **Family 10h Holonomy Integration / I1–I2G / Allowlist** (`codex/family10h-holonomy-integration-v1`) | `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/carrier_state_tomography/family10h_holonomy_integration_v1/` and `THOUGHT/LAB/CAT_CAS/tests/family10h_holonomy_integration/` |
| **HOLO_WEIGHTS / MoE Program / Qwen Weight Compression** (`codex/holo-weights-continuation`) | `THOUGHT/LAB/HOLO_WEIGHTS/` |
| **External Frontiers — Exp 51 (Poseidon ZeroClosure)** (`codex/external-frontiers-infinite-compute`) | `THOUGHT/LAB/CAT_CAS/8_external_frontiers/51_poseidon_cryptanalysis/` and `THOUGHT/LAB/CAT_CAS/control/branches/external_frontiers_infinite_compute.json` |
| **External Frontiers — Exp 60 (Catalytic Crypto Bootstrap & External Prizes)** (`backup/local-main-exp60-022f373e`) | `THOUGHT/LAB/CAT_CAS/8_external_frontiers/60_catalytic_crypto_bootstrap/` and `THOUGHT/LAB/CAT_CAS/8_external_frontiers/EXTERNAL_PRIZES.md` |
| **Constraint Relational Trace / Hybrid Event Geometry Proof Campaign** (`origin/codex/constraint-relational-trace-proof-campaign`) | `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/constraint_relational_trace_v1/` and `THOUGHT/LAB/CAT_CAS/tests/constraint_relational_trace/` |
| **Neon Phase Frontier (N1–N7, Phase-QEMU V14)** *(Active)* | Branch `neon/catalytic-phase-frontier` → `.../audio_frequency_wave_substrate/neon_catalytic_phase_frontier/` |
| **Quantum Universal Verification / V14–V29 / E1–E235 Wall & Dynamics Audit** (`codex/catalytic-quantum-universal-verification`, formerly `9_claim_audit/2026_11_29_wall_and_dynamics/`) | `THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator/` and `THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/` *(anti-median tools in `THOUGHT/LAB/CAT_CAS/tools/` + `DIRECTION_LOCK.md`)* |

---

## 3. Exact Provenance of Consolidated Tracks

All files below were imported cleanly into `lab/consolidated` as linear `LAB_PAYLOAD` history (compliant with `CAPABILITY/TOOLS/utilities/lab_scope.py`), with zero cross-track file conflicts:

| Track | Source Branch | Source Commit SHA | Files Imported | Notes |
| :--- | :--- | :--- | ---: | :--- |
| Audio / CATVM / Phase-QEMU V0–V13 | `codex/audio-frequency-wave-substrate` | `50a44aa63` | 2,328 | Superset of `audio-clean-rewrite`, `gate/m133`–`m144`, and `work/audio-catalytic-waveform-ising-*` |
| Audio (rescued untracked) | `agent-governance-system-catvm` working tree | *(untracked 2026-08-05)* | 2 | `f17_global_shift_latent_ladder_convolution_closure.py`, `f17_shared_latent_cubic_hypertree_closure.py` |
| Family 10h Tomography & Cross-Substrate | `codex/family10h-tomography-repair` | `c6670d2e2` | 1,772 | Includes `carrier_state_tomography/` + `cross_substrate_transfer/` |
| Family 10h (rescued untracked) | `agent-governance-system-family10h` working tree | *(untracked 2026-08-05)* | 32 | `carrier_state_tomography/family10h_relation_query_odd_lifecycle_probe_v1/` |
| Family 10h Holonomy Integration | `codex/family10h-holonomy-integration-v1` | `c6eb88518` | 66 | `family10h_holonomy_integration_v1/` (57) + `tests/family10h_holonomy_integration/` (9); contains `origin/archive/family10h-tomography-repair-pre-holonomy-20260802` |
| HOLO_WEIGHTS MoE Program | `codex/holo-weights-continuation` | `2eb60fe4a` | 573 | `THOUGHT/LAB/HOLO_WEIGHTS/` + `THOUGHT/LAB/.gitignore` (MoE program closed: `SOL APPROVES MOE PROGRAM CLOSE`) |
| External Frontiers — Exp 60 | `backup/local-main-exp60-022f373e` | `022f373ea` | 13 | `8_external_frontiers/60_catalytic_crypto_bootstrap/` + `EXTERNAL_PRIZES.md` |
| External Frontiers — Exp 51 | `codex/external-frontiers-infinite-compute` | `ef8e715ef` | 36 | `8_external_frontiers/51_poseidon_cryptanalysis/` + branch control record |
| Constraint Relational Trace (Proof Campaign) | `origin/codex/constraint-relational-trace-proof-campaign` | `a1ad59afe` | 153 | All 75 hybrid-event geometry commits ahead of local ref |
| Quantum Universal Verification & Wall/Dynamics Audit (E1–E235) | `codex/catalytic-quantum-universal-verification` | `0182e3067` + 9 untracked (`E215`–`E221`) | 1,400+ | Refactored `9_claim_audit/2026_11_29_wall_and_dynamics/` -> `50_7_wall_and_dynamics_audit/`, rewrote 162 absolute paths, archived 9 ELF binaries to Seagate, brought in `07_quantum_simulator/` V14–V29, `08_chiral_phase_kickback/rust_baremetal/`, `DIRECTION_LOCK.md`, and anti-median `tools/lab_gate.py` |

### Superseded Pre-Rebase Checkpoint Branches (Verified Contained in Track 1)
Every `THOUGHT/LAB/CAT_CAS` research file in these 16 older branches was verified to already exist in `codex/audio-frequency-wave-substrate` (`50a44aa63`) and therefore in `lab/consolidated`:
- `audio-clean-rewrite` (`319118cc4`)
- `gate/m133-push-receipt`, `gate/m134-push-receipt-20260802223715`, `gate/m135-push-receipt-20260802-f2f6c177`, `gate/m136-push-receipt-20260802-0a109be67`, `gate/m140-push-receipt-20260803`, `gate/m141-push-receipt-20260803`, `gate/m142-push-receipt-20260803`, `gate/m143-push-receipt-20260803`, `gate/m144-push-receipt-20260803`
- `work/audio-catalytic-waveform-ising-r0`, `...-v2`, `...-v2-stability`, `...-v3`, `...-v3-repair`, `...-v3-six-site`

---

## 4. Large Gitignored Artifacts — Cold-Archived on Seagate

Local gitignored artifacts and non-Lab diffs from the dormant worktrees were archived (2026-12-03) to:

**`/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/AI/Archive/AGS/01_FULL_REPO_BACKUPS/2026-12-03_worktree_consolidation/`**

1. **`holo-weights_output/` (9.8 GB):** Trained `.holo` models and `.pt` adapters (`qwen_27b_k256.holo` 3.6 GB, `qwen4b_k512.holo` 2.1 GB, `qwen4b_k256.holo` 1.1 GB, `qwen4b_adapters_r256.pt` 903 MB, etc.) from `../agent-governance-system-holo-weights/THOUGHT/LAB/HOLO_WEIGHTS/output/`. *(The 5.0 GB `.venv-cuda` virtual environment was intentionally not archived.)*
2. **`family10h_untracked_runs/` (529 MB, 252 files):** Gitignored run files from `../agent-governance-system-family10h/.../carrier_state_tomography/runs/` (the other 395 files in `runs/` are tracked in Git on `lab/consolidated`).
3. **`catvm_uncommitted_paths_fix.patch`:** Uncommitted 22-line `.git` fallback fix in `CAPABILITY/PRIMITIVES/paths.py` + `CAPABILITY/TESTBENCH/01_core/test_portable_path_firewall.py` from `../agent-governance-system-catvm`.

4. **`quantum_verification_binaries/` (168 KB, 9 ELF binaries + `SHA256SUMS`):** Compiled probe binaries (`e101_walksat`, `openssl_*`, `rsa_*`) archived from `codex/catalytic-quantum-universal-verification` (all `.c` sources remain tracked in `50_7_wall_and_dynamics_audit/experiments/`).

See the [storage manifest](CAT_CAS/docs/STORAGE.md) and the [current recovery guide](_archive/README.md).
