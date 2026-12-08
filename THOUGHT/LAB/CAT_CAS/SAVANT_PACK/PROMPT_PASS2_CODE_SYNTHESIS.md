# SubQ Savant 1.4 -- Pass 2: Post-Refactor Code-Level Audit & Next-Strike Synthesis

You are reviewing the **post-refactor** `THOUGHT/LAB` (`CAT_CAS` + 10 sibling projects)
after we executed your Pass 1 blueprint across Waves 1-5 + Tier A + Tier B:
- Flattened 9-deep trees into `active/`, `dormant_gold/`, `primitives/`, `baselines/`, `archive/`, `control/`, `data/`, `docs/essays/`.
- Retired 571 full-SHA-256-verified duplicate files (`HOLO_WEIGHTS/native/` 431 + `d11` `source_snapshot/` 140) with live pointer manifests and moved 435 MB of `>100 KB` `.tsv` dumps into `CAT_CAS/data/family10h_dumps/`.
- Indexed 332 `CAT_CAS` experiments (`50` Tracks 1-6 + `53` Neon `n1..n44` + `229` Wall Audit `E1..E235`) + 54 `FORMULA/v1` questions + 10 sibling labs + Dormant Gold `ATLAS.md` + `archive/SALVAGE.md`.
- Built and compiled/tested all 8 shared libraries under `CAT_CAS/_lib/` (`no_smuggle_gate.py`, `holo_schema.py`, `evidence_custody.py`, `_lib/c/timing/`, `_lib/audio/dual_lane.c`, `_lib/qemu/phase_tape_common.h`, `_lib/lean/`).

Unlike Pass 1 (docs-only), this pack gives you the **actual source code** of `CAT_CAS/active/`,
`CAT_CAS/_lib/`, core tools, and the highest-signal `dormant_gold/` / `primitives/` bridges
(`d12_jacobian_holonomy_bridge/`, `d04_physical_phase_carrier_p0/`, `d02` silicon phononic,
`p01_catalytic_tape/`, `p03_holo_runtime/`).

Please produce a concrete, unflinching, file-path-grounded Markdown report with these exact 5 sections:

## 1. Final Refactoring & Hygiene Audit (What Is Actually Left Worth Doing?)
Be ruthless and practical -- distinguish **worth doing** from **diminishing-returns churn**:
- Are there any remaining structural leaks, duplicate implementations, broken assumptions, or missing `_lib/` abstractions in `active/`, `_lib/`, `tools/`, or across sibling labs (`FORMULA`, `HOLO`, `HOLO_WEIGHTS`, `EIGEN_BUDDY`, `ORACLE`, `TURBO_SWARM`)?
- Specifically inspect our newly generated `_lib/{c/timing,audio,qemu,lean}` and `_lib/{no_smuggle_gate,holo_schema,evidence_custody}.py` for any subtle bugs, API gaps, or edge cases.
- Explicitly list what we should **STOP refactoring** (already good enough / freeze as evidence).

## 2. Code-Level Audit of `active/` (Bugs, Subtle Smuggling, Frame Drift, Dead Branches)
Inspect the actual `.py` and `.c` code inside:
- `active/c_wall_2_multitape/moonshot_core/`
- `active/c_wall_0_dihedral/` (`wall_and_dynamics_audit/`, `encoding_wall_50_5_10/`, `fold_50_14/`)
- `active/p_vs_np_constraint_trace/`
- `active/external_frontiers/` (Exp 51 Poseidon, Exp 61-63)
- `active/small_wall_phase6/`
Call out any subtle bugs, hidden information leakage/smuggling, misclassified verdicts, or dead code paths that only show up when reading the code line by line.

## 3. Hidden Cross-Lane Mathematical & Algorithmic Bridges Missed in Pass 1
Now that you can see the actual code of `active/` alongside `d12_jacobian_holonomy_bridge/`,
`d04_physical_phase_carrier_p0/`, `d02` (`SILICON_PHONONIC_TARGET.md`), `p01_catalytic_tape/`,
`p03_holo_runtime/`, `dormant_gold/ATLAS.md`, `archive/SALVAGE.md`, and `FORMULA/v1/V1_AUDIT_LEDGER.md`:
- Identify the **top 3-5 concrete cross-lane bridges** (citing exact filenames, functions/theorems, and why combining them avoids already-pruned obstructions in `EXPERIMENT_LEDGER.md` and `TREE_LEDGER.md`).

## 4. Ranked Next-Wave Scientific & Bounty Attack Plan (Top 5 Concrete Strikes)
Rank the **top 5 concrete next experiments / strikes** across `C-Wall 0..4` and the live bounty lanes
(`Exp 51 Poseidon`, `Exp 61-63`, `d12` pushforward, `d04` P0 hardware, `FORMULA` v2.3).
For EACH strike specify:
- **Target wall or bounty** and **why it is NOT already pruned** (explicitly contrasting against `EXPERIMENT_LEDGER.md` / `TREE_LEDGER.md`)
- **Exact entry files** and which `_lib/` primitives it should import
- **Falsification / kill criterion** (what single fast experiment kills it cleanly within 1 day if wrong)
- **Expected payoff** (complexity crossing, bounty prize, or hardware milestone)

## 5. Recommended Execution Order (Next 3 Sprints: Antigravity + DeepSeek Flash Swarm)
Give a crisp 3-sprint action plan specifying what can be parallelized onto DeepSeek Flash workers (`$0`) vs. what requires single-threaded high-rigor coding/proof work, and whether any further Savant pass is needed after Pass 2.
