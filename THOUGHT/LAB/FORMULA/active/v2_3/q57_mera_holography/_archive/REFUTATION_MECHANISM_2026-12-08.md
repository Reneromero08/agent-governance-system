# Adversarial Refutation Report #2: Q57 (`q57_mera_holography`)

- **Date:** 2026-12-08
- **Lens:** Bit-Level Feistel Execution & FormalGen Specification / Provenance / Cross-Lab-Bridge Audit (Attack Surfaces #1 and #6)
- **Target artifacts audited (read-only):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/run_q57_mera_holography.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/q57_mera_holography.mechanism.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/results/q57_metrics.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/results/evidence_q57.json`
- **Reproducible refutation script:** `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_mechanism.py`
- **Verdict:** `REFUTATION`

## Executive Summary (Deliverable A)

Attack Surface #6 (FormalGen specification, domain-preservation, and provenance audit) **REFUTES** `q57_mera_holography.mechanism.json` on three independent, reproducible grounds (R1-R3), while Attack Surface #1 (bit-level Feistel execution, reversibility, and circuit-to-graph causal-cone match) and mechanical receipt/Lean/chain custody **SURVIVED**. First (R1), Morphism 1 (`mera_feistel_maxflow_mincut`, tagged `provenance="derived"`) claims `graph_mincut_bits(A) <= 2 * feistel_rounds` on the declared entry domain `feistel_rounds in [1.0, 16.0]`, but at `feistel_rounds = 1` on `build_mera_primary_graph(N, 1)` for every `N in {8, 16, 32, 64, 128}`, contiguous subregion `A = {1, 2, 3, 4}` (`L = 4, offset = 1`) has exact integer min-cut `4 > 2 * 1 = 2` bits (2.0x violation, because each split endpoint cuts one binary-tree wire plus one top-ring edge), directly falsifying the `"derived"` formula inside its own domain. Second (R2), the entry object `multiscale_feistel_depth` leaves `feistel_rounds` completely unconstrained up to `16.0` (with no domain constraint restricting to `R_small = 2` or linking `feistel_rounds` to `rt_mincut_bits <= 5.0` or `log2(global_bulk_bits)`), intermediate `mera_graph_cut_bound` drops `feistel_rounds` and allows `graph_mincut_bits in [0.0, 12.0]`, and Morphism 2 (`rt_cut_to_boundary_entropy_bridge`, `rt_mincut_bits = graph_mincut_bits`) fails domain preservation `f(D_X) subset D_Y` for every `graph_mincut_bits in (4.0, 12.0]` -- including Q57's own Primary MERA `N = 64` exact worst-case min-cut of `6` bits `> 5.0` for all `d_rounds in {3, 4, 5, 6}` (including Q07's exit witness `composed_df = 4.0`), while `feistel_rounds = 16.0` exceeds both `mera_graph_cut_bound` (`2 * 16 = 32 > 12`) and `log2(128) = 7` (`build_mera_primary_graph(128, 16)` raises `ValueError`). Third (R3), the over-wide `global_bulk_bits in [4.0, 128.0]` lower bound violates the exit constraint `rt_mincut_bits <= 0.125 * global_bulk_bits` even at `R_small = 2` for `N in {4, 8, 16}` (at `N = 4`, `0.125 * 4 = 0.50` admits zero non-empty connected cuts), causing HiGHS LP to certify the cross-lab `Q57 -> EH-11` bridge via the unphysical zero-cut transfer witness `{'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}`. The real explanation for why Lean 4.35.0 and LP accepted this broken specification is that FormalGen's Lean generator axiomatizes each morphism's `domain_ok` field (`exact f.domain_ok x hx`) without encoding `law_expr` or `LinearConstraint`s, and FormalGen's LP feasibility check tests only non-empty boundary intersection rather than universal domain preservation; tightening the mechanism to `feistel_rounds == 2.0`, `global_bulk_bits in [32.0, 128.0]`, and cut in `[1.0, 4.0]` preserves zero-search composition in both chains with a physical witness (`rt_mincut_bits = 1.0, global_bulk_bits = 32.0`), showing the over-wide boxes were avoidable specification errors.

---

## Detailed Audit Breakdown

### 1. Attack Surface #1: Bit-Level Feistel Execution & Causal-Cone Honesty -- SURVIVED

1. **Reversibility & nontriviality (200 trials, 64-bit & 128-bit):**
   - `mera_feistel_forward` / `mera_feistel_inverse` recovered `200/200` states bit-identically (`residual_bits = 0`) across 64-bit (`R = 2, 6`) and 128-bit (`R = 2, 7`) on both Primary MERA and Diagnostic MERA.
   - `standard_feistel_forward` / `standard_feistel_inverse` recovered `200/200` 64-bit states (`R = 2, 6`, `residual_bits = 0`; note `run_q57_mera_holography.py` implements 64-bit standard Feistel only, matching the brief; an independent 128-bit reference check also recovered `200/200`).
   - All conditions exhibited `200/200` forward state changes, `200/200` key dependence (`k1 != k2`), and strong neighbor coupling (`neighbor_dep(bit0) = 166/200` to `200/200`; for 1-bit SHA-256 round functions on `R_small = 2` Primary MERA, three 1-bit taps each depend on their input with probability 1/2, giving theoretical coupling rate `1 - (1/2)^3 = 87.5%`, consistent with `166/200` and `170/200`).
2. **Exact bit-circuit vs min-cut graph equivalence:**
   - Reconstructing the undirected interaction graph directly from the gates executed in `mera_feistel_forward` yields an **exact edge-set match** (`exact_edge_set_match = True`) against `build_mera_primary_graph` (`N = 64, R = 2`: `112` edges / `112` XOR ops; `N = 64, R = 6`: `126` edges / `126` XOR ops; `N = 128, R = 2`: `224` edges / `224` XOR ops; `N = 128, R = 7`: `254` edges / `254` XOR ops) and `build_mera_disentangler_graph` (`N = 64, R = 2`: `144` edges; `N = 64, R = 6`: `189` edges).
3. **Empirical causal cones & bit-level information bottleneck:**
   - Across 200 random `(state, key)` pairs on `N = 64, R_small = 2` Primary MERA, `0/64` input sites leaked outside their coarse block `{4b..4b+3}` plus clockwise top-ring neighborhood (1 hop for odd blocks via `TOP_O`; 2 hops for even blocks via `TOP_E -> TOP_O`).
   - At `offset = 0`, single-bit flips inside `A = [0..L-1]` leaked to at most `1-2` sites in `A^c` for all `L in {4, 8, 12, 16, 24, 32}`, and at most `5` sites across all 64 cyclic shifts (strictly constant in `L`).
   - Direct information-theoretic enumeration at `offset = 0` confirmed that varying `A` (with `A^c` and key fixed) produces at most `2` distinct `A^c` outputs (`<= 1` bit outgoing), and varying `A^c` produces at most `2` distinct `A` outputs (`<= 1` bit incoming), totaling `<= 2` bits across `(A, A^c)` -- matching exact graph `min_cut(offset = 0) = 2` -- whereas `standard_feistel_forward(N = 64, R = 2)` yields `64/64` distinct left-half outputs (extensive).

### 2. Attack Surface #2 (Attack Surface #6): FormalGen Spec, Provenance, Bounds, Tolerances, Lean 4.35.0 & Cross-Lab Bridge -- REFUTED

#### What passed mechanically:
- **Custody & Lean 4.35.0:**
  - `audit_evidence_file(results/evidence_q57.json) == []`.
  - `receipt.parent_receipt_hash == formalgen_certification.mechanism_receipt_hash == 6ad66c95c9dba537b473bada07912d1bdbc2f29088c76eb2fa454f54e5b16bb4`.
  - `upstream_receipt_hash == 662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13` (matches Q25).
  - `metrics_sha256` and `record_sha256` both match exact recomputed digests; `source_review` passes with `issues=[]`.
  - Live Lean 4.35.0 returns `lean_kernel_verified` (`passed=True`) with exact `lean_lock_sha256 == a995eb0cf0d120c97ea8784d12215b2d92fa7eaa07bf6108487bdec482c27082`.
- **Zero-search chains:**
  - 3-question `v2_3` chain `q25_sigma -> q07_multiscale -> q57_mera_holography`: `assembled=True, certified=True, lean=lean_kernel_verified, lock=44915b31fecd70b605ad223c9e3074758efc1b2a35f11f077add39aa2928e85a, receipt_errors=[]`.
  - Cross-lab bridge `q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry`: `assembled=True, certified=True, lean=lean_kernel_verified, lock=af45f742b40981c64eb20ab83ad37041583e3ec9a0de31646db2be991d3a7190, receipt_errors=[]`.
  - 4-mechanism chain `q25_sigma -> q07_multiscale -> q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry`: `assembled=True, certified=True, lean=lean_kernel_verified, lock=ab1770679d81dde1b7931fa452fdc0cac67239123429fe3ebb3a6467f9832e7c, receipt_errors=[]`.
- **`NumericalTestSpec` boundary tolerances (11/11 fail-closed):**
  - All 11 `NumericalTestSpec` tolerances reject synthetic failing probes just past their P-004 boundaries (`11/11` rejected, plus upper slope `2.01001` rejected).
  - **Secondary omission note:** `c1_rsmall2_off0_slope` checks only `offset = 0` (`slope = 0.0 <= 0.01`), omitting `mean_shift` (`0.022059`) and `max_shift` (`0.022059`) over `L in {4, 8, 12, 16, 24, 32}`, both of which fail `rel_tol = 0.01` (`passed=False`) due to the finite-block step `3 -> 4` between `L = 4` and `L = 8` (flat `0.0` for `L >= 8`).

#### What broke (3 independent refutations):
1. **R1 -- Falsification of `"derived"` Morphism 1 (`mera_feistel_maxflow_mincut`) at `feistel_rounds = 1`:**
   - `multiscale_feistel_depth` explicitly admits `feistel_rounds = 1.0` (`bounds=[1.0, 16.0]`, linear constraint `feistel_rounds >= 1.0`).
   - Morphism 1 (`provenance="derived"`) states `graph_mincut_bits(A) <= 2 * feistel_rounds` on the binary-tree MERA Feistel graph with top-scale 1-bit ring bridge for any contiguous `A` (`L <= N/2`).
   - On `build_mera_primary_graph(N, d_rounds=1)` for every `N in {8, 16, 32, 64, 128}`, contiguous `A = {1, 2, 3, 4}` (`L = 4, offset = 1`) has exact Dinic min-cut `4` bits (`max_flow == cut_edges == 4`), violating `<= 2 * 1 = 2` by `2.0x`.
   - Additionally, Morphism 1 lists `global_bulk_bits >= 4` in `nonzero_guards`, even though `global_bulk_bits` is not a field of its source object `multiscale_feistel_depth`.
2. **R2 -- Unscoped Entry Domain (`feistel_rounds in [1.0, 16.0]`) & Unlinked `rt_mincut_bits <= 5.0` Break Domain Preservation `f(D_X) subset D_Y` on Both Morphisms:**
   - Entry `multiscale_feistel_depth` allows `feistel_rounds = 16.0` with zero upper constraint and zero `nonlinear_constraints` linking `feistel_rounds <= log2(global_bulk_bits)`.
   - For `feistel_rounds in (6.0, 16.0]`, `2 * feistel_rounds in (12.0, 32.0]` exceeds `mera_graph_cut_bound`'s `upper = 12.0`, and `feistel_rounds = 16` cannot even be constructed on any `N = global_bulk_bits <= 128` (`build_mera_primary_graph(128, 16)` raises `ValueError: d_rounds=16 out of range for N=128`).
   - Intermediate `mera_graph_cut_bound` drops `feistel_rounds` completely and allows `graph_mincut_bits in [0.0, 12.0]`. Morphism 2 (`rt_mincut_bits = graph_mincut_bits`) maps into `mera_rt_mincut_surface` (`rt_mincut_bits <= 4.0`, box `[0.0, 5.0]`), failing domain preservation for every `graph_mincut_bits in (4.0, 12.0]`. In particular, Primary MERA `N = 64` produces actual exact worst-case min-cut `6` bits `> 5.0` for EVERY `d_rounds in {3, 4, 5, 6}` (including Q07's witness `composed_df = 4.0` and Q57's own `R_full = 6`), which passes `mera_graph_cut_bound` (`in_mid=True`) yet violates `mera_rt_mincut_surface` (`in_exit=False`) and EH-11's `[0.0, 5.0]` contract. Scoping to `R_small = 2` appears only in prose `assumptions`, not in the formal domain constraints.
3. **R3 -- Over-Wide `global_bulk_bits in [4.0, 128.0]` Violates `rt_mincut_bits <= 0.125 * global_bulk_bits` Even at `R_small = 2`, Certifying an Unphysical Zero-Cut Transfer Witness:**
   - Even at `R_small = 2`, Primary MERA violates `rt_mincut_bits <= 0.125 * global_bulk_bits` for `N = 4` (`off0 = 1, max_shift = 2 > 0.50`), `N = 8` (`max_shift = 3 > 1.00`), and `N = 16` (`max_shift = 4 > 2.00`), holding uniformly only for `N >= 32`.
   - Because `global_bulk_bits = 4.0` and `rt_mincut_bits = 0.0` lie in the over-wide exit box, FormalGen's HiGHS LP certifies `q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry` via the unphysical degenerate witness `{'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}`.
   - Counterfactual verification confirms that honestly scoping the mechanism to `feistel_rounds == 2.0`, `global_bulk_bits in [32.0, 128.0]`, and cut in `[1.0, 4.0]` still assembles zero-search in both chains (`3-chain=True`, `EH-11=True`) with physical witness `{'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}`.

---

## Verbatim Reproducible Run

### Command
```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_mechanism.py; echo "EXIT_CODE=$?"
```

### Verbatim Output (Exit Code `1`)
```text
========================================================================
ATTACK SURFACE 1: BIT-LEVEL FEISTEL EXECUTION & CAUSAL-CONE HONESTY
========================================================================

--- 1A. 200-Trial Reversibility, Key Dependence & Neighbor Coupling ---
  primary_n64_r2  : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=166/200
  primary_n64_r6  : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=195/200
  diag_n64_r2     : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=189/200
  diag_n64_r6     : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=200/200
  std_n64_r2      : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=200/200
  std_n64_r6      : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=200/200
  primary_n128_r2 : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=170/200
  primary_n128_r7 : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=199/200
  diag_n128_r2    : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=183/200
  diag_n128_r7    : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=200/200
  std_n128_r2_ref : exact=200/200 res_bits=0 changed=200/200 key_dep=200/200 neighbor_dep(bit0)=200/200

--- 1B. Bit-Circuit Gate Graph vs Min-Cut Graph Exact Equivalence ---
  Primary MERA N=64 R=2   : |E_graph|=112, |E_circuit|=112, xor_ops=112, exact_edge_set_match=True
  Primary MERA N=64 R=6   : |E_graph|=126, |E_circuit|=126, xor_ops=126, exact_edge_set_match=True
  Primary MERA N=128 R=2  : |E_graph|=224, |E_circuit|=224, xor_ops=224, exact_edge_set_match=True
  Primary MERA N=128 R=7  : |E_graph|=254, |E_circuit|=254, xor_ops=254, exact_edge_set_match=True
  Diag MERA N=64 R=2      : |E_graph|=144, |E_circuit|=144, xor_ops=192, exact_edge_set_match=True
  Diag MERA N=64 R=6      : |E_graph|=189, |E_circuit|=189, xor_ops=252, exact_edge_set_match=True

--- 1C. Empirical Causal Cone & Leakage Audit (N=64, R_small=2 Primary MERA) ---
  All 64 input sites confined to block + clockwise top-ring neighborhood: violations=0/64
  Sample cones: bit 0 (even blk 0) -> [0, 1, 2, 4, 8]; bit 4 (odd blk 1) -> [4, 5, 6, 8]
  L= 4: off0 leaked_Ac_sites=[4, 8] (count=2), max_over_64_shifts=5
  L= 8: off0 leaked_Ac_sites=[8] (count=1), max_over_64_shifts=5
  L=12: off0 leaked_Ac_sites=[12, 16] (count=2), max_over_64_shifts=5
  L=16: off0 leaked_Ac_sites=[16] (count=1), max_over_64_shifts=5
  L=24: off0 leaked_Ac_sites=[24] (count=1), max_over_64_shifts=5
  L=32: off0 leaked_Ac_sites=[32] (count=1), max_over_64_shifts=5

--- 1D. Bit-Level Information Bottleneck (Primary MERA R=2 vs Standard Feistel R=2) ---
  Primary MERA N=64 R=2 L= 4 (off=0): max_distinct_Ac_outs=2 (<=2 => <=1 bit out), max_distinct_A_outs=2 (<=2 => <=1 bit in)
  Primary MERA N=64 R=2 L= 8 (off=0): max_distinct_Ac_outs=2 (<=2 => <=1 bit out), max_distinct_A_outs=2 (<=2 => <=1 bit in)
  Primary MERA N=64 R=2 L=16 (off=0): max_distinct_Ac_outs=2 (<=2 => <=1 bit out), max_distinct_A_outs=2 (<=2 => <=1 bit in)
  Primary MERA N=64 R=2 L=32 (off=0): max_distinct_Ac_outs=2 (<=2 => <=1 bit out), max_distinct_A_outs=2 (<=2 => <=1 bit in)
  Standard Feistel N=64 R=2 L=32 (right->left): distinct left outputs=64/64 (extensive)

Attack Surface 1 Status: SURVIVED (no refutation found)

========================================================================
ATTACK SURFACE 2: FORMALGEN SPEC, PROVENANCE, BOUNDS, TOLERANCES & CHAINS
========================================================================

--- 2A. Receipt Custody & Live Lean 4.35.0 Verification ---
  audit_evidence_file(evidence_q57.json): []
  parent_receipt_hash == mechanism_receipt_hash: True (6ad66c95c9dba537b473bada07912d1bdbc2f29088c76eb2fa454f54e5b16bb4)
  upstream_receipt_hash matches Q25: True (662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13)
  metrics_sha256 match: True; record_sha256 match: True
  source_review: passed=True, issues=[]
  live Lean 4.35.0: status=lean_kernel_verified, passed=True, lock_match=True (a995eb0cf0d120c97ea8784d12215b2d92fa7eaa07bf6108487bdec482c27082)

--- 2B. Zero-Search Compositional Chain & Cross-Lab Bridge Audit ---
  v2_3_3chain      (q25_sigma -> q07_multiscale -> q57_mera_holography): assembled=True, certified=True, lean=lean_kernel_verified, lock=44915b31fecd70b605ad223c9e3074758efc1b2a35f11f077add39aa2928e85a, receipt_errors=[]
    transfer_witnesses=[{'d:coherence_sigma': 0.00390625, 'd:hash_entropy_bits': 0.0, 'r:fragment_df_a': 1.0, 'r:fragment_df_b': 1.0}, {'d:composed_df': 2.0, 'd:coherence_sigma': 1.0, 'd:composed_survival_factor': 0.0}]
  cross_lab_eh11   (q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry): assembled=True, certified=True, lean=lean_kernel_verified, lock=af45f742b40981c64eb20ab83ad37041583e3ec9a0de31646db2be991d3a7190, receipt_errors=[]
    transfer_witnesses=[{'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}]
  full_4chain      (q25_sigma -> q07_multiscale -> q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry): assembled=True, certified=True, lean=lean_kernel_verified, lock=ab1770679d81dde1b7931fa452fdc0cac67239123429fe3ebb3a6467f9832e7c, receipt_errors=[]
    transfer_witnesses=[{'d:coherence_sigma': 0.00390625, 'd:hash_entropy_bits': 0.0, 'r:fragment_df_a': 1.0, 'r:fragment_df_b': 1.0}, {'d:composed_df': 2.0, 'd:coherence_sigma': 1.0, 'd:composed_survival_factor': 0.0}, {'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}]

--- 2C. REFUTATION R1: 'derived' Bound <= 2*feistel_rounds Falsified at d_rounds=1 ---
  Morphism 1 (mera_feistel_maxflow_mincut): provenance='derived', entry feistel_rounds bounds=[1.0, 16.0], d_rounds=1 admissible=True
  Primary MERA N=  8, d_rounds=1, A={1,2,3,4} (L=4, off=1): exact_min_cut=4 > 2*1=2 -> VIOLATES derived law=True
  Primary MERA N= 16, d_rounds=1, A={1,2,3,4} (L=4, off=1): exact_min_cut=4 > 2*1=2 -> VIOLATES derived law=True
  Primary MERA N= 32, d_rounds=1, A={1,2,3,4} (L=4, off=1): exact_min_cut=4 > 2*1=2 -> VIOLATES derived law=True
  Primary MERA N= 64, d_rounds=1, A={1,2,3,4} (L=4, off=1): exact_min_cut=4 > 2*1=2 -> VIOLATES derived law=True
  Primary MERA N=128, d_rounds=1, A={1,2,3,4} (L=4, off=1): exact_min_cut=4 > 2*1=2 -> VIOLATES derived law=True
  Morphism 1 nonzero_guards=['feistel_rounds >= 1', 'global_bulk_bits >= 4'] vs src fields=['coherence_sigma', 'feistel_rounds'] (undeclared guard field 'global_bulk_bits' not in src!)

--- 2D. REFUTATION R2: Unscoped Entry [1, 16] & Unlinked rt_mincut_bits <= 5.0 ---
  Entry feistel_rounds= 2.0: admissible=True, 2*feistel_rounds= 4.0, <=12.0(mid)? True, <=5.0(exit)? True, <=4.0(exit_lc)? True
  Entry feistel_rounds= 3.0: admissible=True, 2*feistel_rounds= 6.0, <=12.0(mid)? True, <=5.0(exit)? False, <=4.0(exit_lc)? False
  Entry feistel_rounds= 4.0: admissible=True, 2*feistel_rounds= 8.0, <=12.0(mid)? True, <=5.0(exit)? False, <=4.0(exit_lc)? False
  Entry feistel_rounds= 6.0: admissible=True, 2*feistel_rounds=12.0, <=12.0(mid)? True, <=5.0(exit)? False, <=4.0(exit_lc)? False
  Entry feistel_rounds= 7.0: admissible=True, 2*feistel_rounds=14.0, <=12.0(mid)? False, <=5.0(exit)? False, <=4.0(exit_lc)? False
  Entry feistel_rounds=16.0: admissible=True, 2*feistel_rounds=32.0, <=12.0(mid)? False, <=5.0(exit)? False, <=4.0(exit_lc)? False
  Actual Primary MERA N=64 worst-case min-cut vs Morphism 2 (rt_mincut_bits = graph_mincut_bits):
    N=64 d_rounds=1: worst_cut=4 bits -> in_mid=True, under identity map in_exit=True (rt_mincut_bits<=5.0? True)
    N=64 d_rounds=2: worst_cut=4 bits -> in_mid=True, under identity map in_exit=True (rt_mincut_bits<=5.0? True)
    N=64 d_rounds=3: worst_cut=6 bits -> in_mid=True, under identity map in_exit=False (rt_mincut_bits<=5.0? False)
    N=64 d_rounds=4: worst_cut=6 bits -> in_mid=True, under identity map in_exit=False (rt_mincut_bits<=5.0? False)
    N=64 d_rounds=5: worst_cut=6 bits -> in_mid=True, under identity map in_exit=False (rt_mincut_bits<=5.0? False)
    N=64 d_rounds=6: worst_cut=6 bits -> in_mid=True, under identity map in_exit=False (rt_mincut_bits<=5.0? False)
  build_mera_primary_graph(N=128, d_rounds=16) raises ValueError: 'd_rounds=16 out of range for N=128'

--- 2E. REFUTATION R3: Over-Wide global_bulk_bits [4, 128] & Degenerate Zero-Cut Witness ---
  R_small=2 N=  4 (L= 2): off0=1, max_shift=2, 0.125*N= 0.50 -> off0_in_exit=False, max_in_exit=False
  R_small=2 N=  8 (L= 4): off0=1, max_shift=3, 0.125*N= 1.00 -> off0_in_exit=True, max_in_exit=False
  R_small=2 N= 16 (L= 8): off0=2, max_shift=4, 0.125*N= 2.00 -> off0_in_exit=True, max_in_exit=False
  R_small=2 N= 32 (L=16): off0=2, max_shift=4, 0.125*N= 4.00 -> off0_in_exit=True, max_in_exit=True
  R_small=2 N= 64 (L=32): off0=2, max_shift=4, 0.125*N= 8.00 -> off0_in_exit=True, max_in_exit=True
  R_small=2 N=128 (L=64): off0=2, max_shift=4, 0.125*N=16.00 -> off0_in_exit=True, max_in_exit=True
  Cross-lab LP transfer witness (Q57 -> EH-11): {'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}
  Counterfactual tightly scoped R_small=2 (feistel_rounds==2, N in [32,128], cut in [1,4]): 3-chain=True, EH-11=True, physical_EH11_witness={'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}

--- 2F. NumericalTestSpec Fail-Closed Boundary Probes (11/11 Tests) ---
  c1_rsmall2_bound_excess           : pred=0.0 tol=0.000 probe=    1e-06 -> passed=False (rel_err=1e-06)
  c1_rsmall2_off0_slope             : pred=0.0 tol=0.010 probe= 0.010001 -> passed=False (rel_err=0.010001)
  c1_rfull6_bound_excess            : pred=0.0 tol=0.000 probe=    1e-06 -> passed=False (rel_err=1e-06)
  c1_rfull6_half_ratio_excess       : pred=0.0 tol=0.000 probe=    1e-06 -> passed=False (rel_err=1e-06)
  c1_rfull6_log_beats_lin           : pred=1.0 tol=0.000 probe=        0 -> passed=False (rel_err=1)
  c2_std_feistel_r2                 : pred=1.0 tol=0.001 probe= 0.998999 -> passed=False (rel_err=0.001001)
  c2_std_feistel_slope              : pred=2.0 tol=0.005 probe=  1.98999 -> passed=False (rel_err=0.005005)
  c2_shuffled_ratio_shortfall       : pred=0.0 tol=0.000 probe=    1e-06 -> passed=False (rel_err=1e-06)
  control_maxflow_mincut_audit      : pred=0.0 tol=0.000 probe=        1 -> passed=False (rel_err=1)
  control_bit_reversibility         : pred=1.0 tol=0.000 probe= 0.996667 -> passed=False (rel_err=0.00333333)
  cross_lab_eh11_zero_search_bridge : pred=1.0 tol=0.000 probe=        0 -> passed=False (rel_err=1)
  c2_std_feistel_slope (upper)      : pred=2.0 tol=0.005 probe=  2.01001 -> passed=False (rel_err=0.005005)
  Boundary rejection tally: 11/11 (plus upper slope rejected=True)
  Secondary omission audit (R_small=2 L in {4..32}): off0_slope=0.000000, mean_shift_slope=0.022059, max_shift_slope=0.022059 -> feeding max_shift_slope into rel_tol=0.01 gives passed=False (note: flat 0.0 for L>=8; finite-block step 3->4 occurs between L=4 and L=8).

Attack Surface 2 Status: REFUTED (3 findings)

========================================================================
FINAL SUMMARY
========================================================================
  [1] R1: Morphism 1 ('mera_feistel_maxflow_mincut', provenance='derived') asserts graph_mincut_bits(A) <= 2*feistel_rounds on entry domain feistel_rounds in [1.0, 16.0], but at feistel_rounds=1 on build_mera_primary_graph(N, 1) for N in {8,16,32,64,128}, A={1,2,3,4} achieves exact min_cut=4 > 2*1=2 (2.0x violation).
  [2] R2: Entry object multiscale_feistel_depth admits feistel_rounds in [1.0, 16.0] with no upper constraint or link to rt_mincut_bits <= 5.0 (or <= 4.0); intermediate mera_graph_cut_bound drops feistel_rounds and allows graph_mincut_bits in [0.0, 12.0]; Morphism 2 (rt_mincut_bits = graph_mincut_bits) fails domain preservation f(D_X) <= D_Y for all graph_mincut_bits in (4.0, 12.0], including actual Primary MERA N=64 min-cut=6 > 5.0 at d_rounds in {3,4,5,6} (and Q07 witness composed_df=4.0), and feistel_rounds=16 exceeds both mera_graph_cut_bound (2*16=32 > 12) and log2(global_bulk_bits)<=7.
  [3] R3: global_bulk_bits lower bound 4.0 violates exit linear constraint rt_mincut_bits <= 0.125 * global_bulk_bits even at R_small=2 for N in {4, 8, 16} (N=4 allows only rt_mincut_bits <= 0.5, impossible for any connected graph cut >= 1), causing FormalGen HiGHS LP to certify Q57 -> EH-11 via the unphysical zero-cut transfer witness {'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}.
FINAL VERDICT: REFUTATION
EXIT_CODE=1
```
