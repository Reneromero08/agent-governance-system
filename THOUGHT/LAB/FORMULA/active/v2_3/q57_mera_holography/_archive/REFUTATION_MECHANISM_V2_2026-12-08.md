# Adversarial Refutation Report #2 (Post-Remediation V2): Q57 (`q57_mera_holography`)

- **Date:** 2026-12-08
- **Lens:** Post-Remediation Audit -- Bit-Level Feistel Execution & FormalGen Specification / Provenance / Cross-Lab-Bridge Audit (Attack Surfaces #1 and #6)
- **Prior refutation audited:** `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/_archive/REFUTATION_MECHANISM_2026-12-08.md` (R1, R2, R3)
- **Target artifacts audited (read-only):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/q57_mera_holography.mechanism.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/run_q57_mera_holography.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/results/q57_metrics.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/results/evidence_q57.json`
  - `THOUGHT/LAB/CAT_CAS/active/entropy_hardening/eh11_holographic_rt_geometry.mechanism.json`
- **Reproducible independent audit script:** `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_mechanism_v2.py`
- **Verdict:** `UNREFUTED`

## Executive Summary (Deliverable B)

Every adversarial attack against the remediated Q57 (`q57_mera_holography`) mechanism, runner, metrics, sealed evidence, cross-lab bridge, and bit-level Feistel implementation **failed to break the claim** (`0` findings; exit code `0`). All three prior FormalGen domain-scoping bugs (`R1`, `R2`, `R3`) are completely eliminated with zero loopholes: entry `multiscale_feistel_depth` strictly pins `feistel_rounds` to `[2.0, 2.0]` with `LinearConstraint(feistel_rounds == 2.0)` and every morphism `nonzero_guards` entry references only declared source fields; universal domain preservation `f(D_X) <= D_Y` holds across all `10,752` contiguous boundary subregions (`N in {32, 64, 128}`, every integer `L in 1..N/2`, every cyclic shift `0..N-1`), matching an independent from-scratch Edmonds-Karp solver (`208/208` exact matches, `0` Dinic audit failures) with exact achieved cut set `{1, 2, 3, 4}` (strictly inside `[1, 4]` and `<= 0.125 * N`) and identical intermediate/exit polytopes `[1.0, 4.0] x [32.0, 128.0]`; and the cross-lab bridge `q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry` has universal exit-to-entry inclusion `[1.0, 4.0] subset [0.0, 5.0]`, zero-search assembly, live Lean 4.35.0 `lean_kernel_verified` certification, and a strictly physical exact-rational transfer witness `{'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}` realized on `Primary MERA (N=32, R=2, L=2, offset=0)`. All `13/13` `NumericalTestSpec` checks fail closed against synthetic probes `eps = 1e-5` past every P-004 / remediation boundary (both sides for two-sided bounds), custody and live Lean 4.35.0 hashes match bit-for-bit, and `200/200` bit-level Feistel reversibility, exact graph-to-circuit edge equivalence, tight bit-level information bottlenecks (`2.00 <= 2` and `4.00 <= 4`), and `100`-seed shuffle controls all hold.

---

## Attack Surface Audit & Why Every Attack Failed

### 1. R1 Elimination & FormalGen Specification / Provenance Audit -- FAILED TO BREAK
- **Attack attempted:** Probe `multiscale_feistel_depth` with `feistel_rounds in {0.0, 1.0, 1.99999, 2.0, 2.00001, 3.0, 4.0, 6.0, 7.0, 16.0}` under exact rational (`fractions.Fraction`) verification; parse every `nonzero_guards` identifier against declared `src` object fields; audit `provenance` tags, `source_review`, `validate_mechanism_diagram`, object witnesses, and self-feasibility.
- **Why it failed to break Q57:**
  - `feistel_rounds` is strictly pinned to `[2.0, 2.0]` (`strict_lower=False, strict_upper=False`) plus `LinearConstraint(feistel_rounds == 2.0)`. Every value other than `2.0` -- including prior `R1` counterexample `feistel_rounds = 1.0` and `R2` values `3.0..16.0` -- is rejected (`admissible=False`).
  - `mera_feistel_maxflow_mincut` (`provenance="derived"`) lists `nonzero_guards = ["feistel_rounds >= 2"]` (only declared `src` field `feistel_rounds`; the pre-remediation undeclared `global_bulk_bits >= 4` guard is gone).
  - `rt_cut_to_boundary_entropy_bridge` (`provenance="assumed"`) lists `nonzero_guards = ["graph_mincut_bits >= 1", "global_bulk_bits >= 32"]` (only declared `src` fields `graph_mincut_bits`, `global_bulk_bits`), honestly separating graph max-flow combinatorics (`"derived"`) from discrete Ryu-Takayanagi entropy identification (`"assumed"`).
  - All three object witnesses (`multiscale_feistel_depth`, `mera_graph_cut_bound`, `mera_rt_mincut_surface`) pass exact rational verification and `check_joint_feasibility` self-feasibility; `source_review(mech)` passes (`issues=[]`) and `validate_mechanism_diagram(mech) == []`.

### 2. R2 Elimination & Exhaustive Universal Domain-Preservation Audit -- FAILED TO BREAK
- **Attack attempted:** Search for ANY counterexample `(N, L, offset)` across `N in {32, 64, 128}`, ALL integer `L in {1, ..., N/2}` (including odd `L`, `L=1`, `L=2`, `L=3`, strictly stronger than `{4..N/2}`), and ALL `N` cyclic shifts (`10,752` contiguous subregions total) where exact Dinic min-cut leaves `[1, 4]` or exceeds `0.125 * N`; cross-verify Dinic against an independent from-scratch Edmonds-Karp solver (`208` boundary/odd/full-scale checks); check Diagnostic MERA (`R=2`) and Primary MERA (`R_full=6, 7`) exhaustively across all `L in 1..N/2`; and probe Morphism 2 (`rt_cut_to_boundary_entropy_bridge`) across `14` boundary and leaking `(cut, N)` points including pre-remediation failures `(0, 32)`, `(5, 64)`, `(6, 64)`, `(12, 64)`, and `(1, 4..16)`.
- **Why it failed to break Q57:**
  - Across all `10,752` Primary MERA `R_small=2` contiguous subregions (`N=32`: `512`; `N=64`: `2,048`; `N=128`: `8,192`), `0` violations occurred: exact cuts lie universally in `[1, 4]` and `<= 0.125 * N` (`4.0`, `8.0`, `16.0`), with `0` Edmonds-Karp mismatches and `0` Dinic residual-cut audit failures.
  - The achieved integer cut set is `{1, 2, 3, 4}` (non-vacuous: both endpoints `1` and `4` are realized).
  - Exhaustive Diagnostic MERA `R=2` (`N in {32, 64, 128}`) stays in `[2, 4] <= 4` (`0` violations), and exhaustive Primary MERA `R_full` (`N=64, R=6`: `[1, 6] <= 12`; `N=128, R=7`: `[1, 7] <= 14`) has `0` violations across all `L in 1..N/2`.
  - Intermediate `mera_graph_cut_bound` and exit `mera_rt_mincut_surface` define the identical polytope `[1.0, 4.0] x [32.0, 128.0]` with `cut <= 4.0` and `cut <= 0.125 * global_bulk_bits` (which holds identically on `[1, 4] x [32, 128]` because `0.125 * 32 = 4.0`), so Morphism 2's identity map satisfies `f(D_X) == D_Y` universally (`14/14` boundary/rejection probes exact).

### 3. R3 Elimination & Cross-Lab Bridge (`Q57 -> CAT_CAS EH-11`) Audit -- FAILED TO BREAK
- **Attack attempted:** Inspect Q57 exit vs EH-11 entry inclusion, run `assemble_domain_chain_proof([q57, eh11])`, live Lean 4.35.0 `FormalGenPipeline.certify_chain(...)`, and `CompositionalGraph([q57, eh11])` directionality/pruning; attempt to trigger an unphysical transfer witness (`rt_mincut_bits < 1.0` or `global_bulk_bits < 32.0`) or a reverse spurious edge `EH-11 -> Q57`.
- **Why it failed to break Q57:**
  - `Q57.exit` (`rt_mincut_bits in [1.0, 4.0]`, `global_bulk_bits in [32.0, 128.0]`) is universally contained inside `EH11.entry` (`rt_mincut_bits in [0.0, 5.0]`, zero extra constraints).
  - Zero-search assembly succeeds (`zero_search_assembled=True`), live Lean 4.35.0 certifies `lean_kernel_verified` (`certified=True`, `receipt_errors=[]`), and both `lean_lock_sha256` (`63899e0fcf118770020515d97e9435791a8096d8ee91b597ac5cea7921ce275f`) and `chain_certificate_sha256` (`0cfe4878af2d03edb3bb82cd7424b285a1029bfc70bcb3fe2b9a40dfb326d99f`) match `q57_metrics.json` and `evidence_q57.json`.
  - Exact-rational LP transfer witness is `{'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}` -- strictly physical (`rt >= 1.0`, `N >= 32.0`) and realized directly by `Primary MERA (N=32, R=2, L=2, offset=0)` (`exact_min_cut = 1`).
  - `CompositionalGraph([q57, eh11])` achieves `compositional_precision = 1.0` with `total_certified_chains = 1` (forward `q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry` only; reverse direction pruned).

### 4. All 13 `NumericalTestSpec` Fail-Closed Boundary Probes (`eps = 1e-5`) -- FAILED TO BREAK
- **Attack attempted:** Feed synthetic failing values `eps = 1e-5` past every single P-004 / remediation boundary (both lower and upper bounds on two-sided slope checks) into `formalgen.pipeline.run_numerical_test(...)` across all `13` tests in `evidence_q57.json`.
- **Why it failed to break Q57:**
  - `13/13` tests fail closed (`passed=False`) on every `eps = 1e-5` boundary probe, including `c1_rsmall2_bound_excess`, `c1_rsmall2_off0_slope`, `c1_rsmall2_n64_max_shift_slope_l_ge_8`, `c1_rsmall2_n128_max_shift_slope`, `c1_rfull6_bound_excess`, `c1_rfull6_half_ratio_excess`, `c1_rfull6_log_beats_lin`, `c2_std_feistel_r2`, `c2_std_feistel_slope` (both `1.98999` and `2.01001`), `c2_shuffled_ratio_shortfall`, `control_maxflow_mincut_audit`, `control_bit_reversibility`, and `cross_lab_eh11_zero_search_bridge`.
  - Non-fatal transparency note: `predeclared_test_criteria` in `q57_mera_holography.mechanism.json` mentions `max_shift L>=8 slope == 0.0` (matching the exact measured `0.0`), while `c1_rsmall2_n64_max_shift_slope_l_ge_8` enforces P-004's preregistered threshold `rel_tol = 0.01` (`<= 0.01 bits/site`, failing closed at `0.01001`). This matches P-004 and does not dodge any preregistered falsifier.

### 5. Custody, Live Lean 4.35.0 & Bit-for-Bit Reproducibility Audit -- FAILED TO BREAK
- **Attack attempted:** Check `audit_evidence_file(evidence_q57.json)`, recompute every SHA-256 digest (`metrics_sha256`, `record_sha256`, `receipt.pre_sha256`, `receipt.post_sha256`), re-run live Lean 4.35.0 registration against `UPSTREAM_Q25_RECEIPT_HASH` and compare `lean_lock_sha256` and `mechanism_receipt_hash`, verify ASCII-only encoding across all 4 Q57 artifacts, and recompute core sweeps and controls in memory vs `results/q57_metrics.json`.
- **Why it failed to break Q57:**
  - `audit_evidence_file(evidence_q57.json) == []`.
  - `metrics_sha256 == a914aee54261a676d60d4f2c583a1cb6a11c8f3b6d40d606ad9ae0cf72557815` (exact match to `results/q57_metrics.json`).
  - `record_sha256 == receipt.pre_sha256 == 01287222e4b771b9f2ae5b124afde95c99f92472d5c4ca4b084f60ba68d2b756` (exact match).
  - `receipt.parent_receipt_hash == mechanism_receipt_hash == 724a7bdc8b19538df5c4d157660fc8f3bff0f1ec7a5ddd877dd27daeb5ca4ce3` (exact match to live recomputed `FormalGenPipeline.register_mechanism(...)`).
  - `upstream_receipt_hash == 662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13` (matches Q25).
  - `receipt.post_sha256 == sha256_record(clean_evidence)` (`True`).
  - Live Lean 4.35.0 returns `lean_kernel_verified` (`accepted=True`) with exact `lean_lock_sha256 == 3a0ac4fd9df3b17a567117ae72c8f7de25c2cc19b602f839dc0b27058b70ef0f`.
  - All 4 audited Q57 artifacts are strictly ASCII-only (`0` non-ASCII bytes), and in-memory recomputation matches `results/q57_metrics.json` bit-for-bit.

### 6. Bit-Level Feistel Reversibility, Graph-to-Circuit Equivalence, Bottleneck & 100-Seed Shuffle Audit -- FAILED TO BREAK
- **Attack attempted:** Execute `200` random `(state, key)` forward+inverse trials across `12` conditions spanning `N in {32, 64, 128}` (Primary MERA, Diagnostic MERA, Standard Feistel), verify exact gate-graph to min-cut graph edge-set match across `8` configurations, measure direct bit-level information bottleneck at both `offset=0` (cut `2`) and worst-case shift `offset=1, L=8` (cut `4`), and test wire-shuffled control over `100` fresh PRNG seeds (`seed=999999`).
- **Why it failed to break Q57:**
  - `200/200` bit-identical recovery (`residual_bits=0`), `200/200` nontrivial forward changes, and `200/200` key dependence across all `12/12` conditions.
  - Exact edge-set match (`exact_edge_match=True`) on all `8/8` configurations (`N=32, 64, 128`).
  - Bit-level information bottleneck matches exact graph min-cut tightly with zero overflow (`N=32 L=16 off=0`: `2.00 <= 2`; `N=64 L=32 off=0`: `2.00 <= 2`; `N=64 L=8 off=1`: `4.00 <= 4`).
  - Fresh `100`-seed wire-shuffled controls remain well above the `3.0x` falsifier against worst-case MERA shift (`R=2`: `mean=22.03`, `5.51x`; `R=6`: `mean=21.39`, `3.56x`).

---

## Verbatim Reproducible Run

### Command
```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_mechanism_v2.py; echo "EXIT_CODE=$?"
```

### Verbatim Output (Exit Code `0`)
```text
========================================================================
SECTION 1: R1 ELIMINATION & FORMALGEN SPECIFICATION AUDIT
========================================================================
  source_review: passed=True, issues=[]
  validate_mechanism_diagram: []
  entry feistel_rounds bounds=[2.0, 2.0], strict=(False,False), eq2_constraint=True -> pinned_to_2=True
  entry probe feistel_rounds= 0.00000: admissible=False (expected=False)
  entry probe feistel_rounds= 1.00000: admissible=False (expected=False)
  entry probe feistel_rounds= 1.99999: admissible=False (expected=False)
  entry probe feistel_rounds= 2.00000: admissible=True (expected=True)
  entry probe feistel_rounds= 2.00001: admissible=False (expected=False)
  entry probe feistel_rounds= 3.00000: admissible=False (expected=False)
  entry probe feistel_rounds= 4.00000: admissible=False (expected=False)
  entry probe feistel_rounds= 6.00000: admissible=False (expected=False)
  entry probe feistel_rounds= 7.00000: admissible=False (expected=False)
  entry probe feistel_rounds=16.00000: admissible=False (expected=False)
  object multiscale_feistel_depth  : witness_exact_rational=True ({'feistel_rounds': 2.0, 'coherence_sigma': 0.5}), self_feasible=True, exact_rat=True
  object mera_graph_cut_bound      : witness_exact_rational=True ({'graph_mincut_bits': 2.0, 'global_bulk_bits': 64.0}), self_feasible=True, exact_rat=True
  object mera_rt_mincut_surface    : witness_exact_rational=True ({'rt_mincut_bits': 2.0, 'global_bulk_bits': 64.0}), self_feasible=True, exact_rat=True
  morphism mera_feistel_maxflow_mincut      : provenance='derived', guards=['feistel_rounds >= 2'], src_fields=['coherence_sigma', 'feistel_rounds'], undeclared=[]
  morphism rt_cut_to_boundary_entropy_bridge: provenance='assumed', guards=['graph_mincut_bits >= 1', 'global_bulk_bits >= 32'], src_fields=['global_bulk_bits', 'graph_mincut_bits'], undeclared=[]

========================================================================
SECTION 2: R2 ELIMINATION & EXHAUSTIVE DOMAIN-PRESERVATION AUDIT
========================================================================
  Primary MERA R_small=2 N= 32 (all L in 1..16, all shifts): subregions= 512, range=[1,4], 0.125*N= 4.0, violations=0
  Primary MERA R_small=2 N= 64 (all L in 1..32, all shifts): subregions=2048, range=[1,4], 0.125*N= 8.0, violations=0
  Primary MERA R_small=2 N=128 (all L in 1..64, all shifts): subregions=8192, range=[1,4], 0.125*N=16.0, violations=0
  Totals: 10752 contiguous subregions checked, achieved_cut_set=[1, 2, 3, 4], independent_EK_checked=208, ek_mismatches=0, tracker_failures=0
  Diag MERA R=2 N=32      : all L in 1..16 range=[2,4] <= 4, violations=0
  Diag MERA R=2 N=64      : all L in 1..32 range=[2,4] <= 4, violations=0
  Diag MERA R=2 N=128     : all L in 1..64 range=[2,4] <= 4, violations=0
  Primary MERA R=6 N=64   : all L in 1..32 range=[1,6] <= 12, violations=0
  Primary MERA R=7 N=128  : all L in 1..64 range=[1,7] <= 14, violations=0
  Morphism 2 probe (cut= 0.00000, N= 32.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 0.99999, N= 32.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 1.00000, N= 32.00000): in_mid=True, in_exit=True, expected=True
  Morphism 2 probe (cut= 4.00000, N= 32.00000): in_mid=True, in_exit=True, expected=True
  Morphism 2 probe (cut= 4.00001, N= 32.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 5.00000, N= 64.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 6.00000, N= 64.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut=12.00000, N= 64.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 1.00000, N=  4.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 1.00000, N=  8.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 1.00000, N= 16.00000): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 2.00000, N= 31.99999): in_mid=False, in_exit=False, expected=False
  Morphism 2 probe (cut= 4.00000, N=128.00000): in_mid=True, in_exit=True, expected=True
  Morphism 2 probe (cut= 4.00000, N=128.00001): in_mid=False, in_exit=False, expected=False

========================================================================
SECTION 3: R3 ELIMINATION & CROSS-LAB BRIDGE (Q57 -> EH-11)
========================================================================
  Q57.exit rt_mincut_bits=[1.0, 4.0], global_bulk_bits=[32.0, 128.0]
  EH11.entry rt_mincut_bits=[0.0, 5.0] -> universal_inclusion=True
  zero_search_assembled=True, certified=True, lean=lean_kernel_verified, receipt_errors=[]
  bridge lean_lock=63899e0fcf118770020515d97e9435791a8096d8ee91b597ac5cea7921ce275f (matches_metrics=True)
  bridge cert_sha=0cfe4878af2d03edb3bb82cd7424b285a1029bfc70bcb3fe2b9a40dfb326d99f (matches_metrics=True)
  transfer_witness={'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}, physical(rt>=1,N>=32)=True, realized_by_PrimaryMERA(N=32,R=2,L=2,off=0)=1 (match=True)
  CompositionalGraph([Q57, EH11]): compositional_precision=1.0, total_certified_chains=1, chain_ids=['q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry']

========================================================================
SECTION 4: ALL 13 NumericalTestSpec FAIL-CLOSED BOUNDARY PROBES (eps=1e-5)
========================================================================
  c1_rsmall2_bound_excess               : pred=0.0 tol=0.000 | excess+eps(1e-05)->passed=False, min_cut=0(1)->passed=False
  c1_rsmall2_off0_slope                 : pred=0.0 tol=0.010 | upper+eps(0.01001)->passed=False, lower-eps(-0.01001)->passed=False
  c1_rsmall2_n64_max_shift_slope_l_ge_8 : pred=0.0 tol=0.010 | upper+eps(0.01001)->passed=False, lower-eps(-0.01001)->passed=False
  c1_rsmall2_n128_max_shift_slope       : pred=0.0 tol=0.010 | upper+eps(0.01001)->passed=False, lower-eps(-0.01001)->passed=False
  c1_rfull6_bound_excess                : pred=0.0 tol=0.000 | excess+eps(1e-05)->passed=False, cut=13(1)->passed=False
  c1_rfull6_half_ratio_excess           : pred=0.0 tol=0.000 | excess+eps(1e-05)->passed=False
  c1_rfull6_log_beats_lin               : pred=1.0 tol=0.000 | 1-eps(0.99999)->passed=False, false=0(0)->passed=False
  c2_std_feistel_r2                     : pred=1.0 tol=0.001 | 0.999-eps(0.99899)->passed=False
  c2_std_feistel_slope                  : pred=2.0 tol=0.005 | 1.99-eps(1.98999)->passed=False, 2.01+eps(2.01001)->passed=False
  c2_shuffled_ratio_shortfall           : pred=0.0 tol=0.000 | shortfall+eps(1e-05)->passed=False
  control_maxflow_mincut_audit          : pred=0.0 tol=0.000 | fail+eps(1e-05)->passed=False, 1_fail(1)->passed=False
  control_bit_reversibility             : pred=1.0 tol=0.000 | 1-eps(0.99999)->passed=False, 299/300(0.996667)->passed=False
  cross_lab_eh11_zero_search_bridge     : pred=1.0 tol=0.000 | 1-eps(0.99999)->passed=False, false=0(0)->passed=False
  Fail-closed boundary rejection tally: 13/13

========================================================================
SECTION 5: CUSTODY, LIVE LEAN 4.35.0 & REPRODUCIBILITY AUDIT
========================================================================
  audit_evidence_file(evidence_q57.json): []
  metrics_sha256 match: True (a914aee54261a676d60d4f2c583a1cb6a11c8f3b6d40d606ad9ae0cf72557815)
  record_sha256 & receipt.pre_sha256 match: True (01287222e4b771b9f2ae5b124afde95c99f92472d5c4ca4b084f60ba68d2b756)
  parent_receipt_hash == mechanism_receipt_hash: True (724a7bdc8b19538df5c4d157660fc8f3bff0f1ec7a5ddd877dd27daeb5ca4ce3)
  upstream_receipt_hash matches Q25: True (662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13)
  receipt.post_sha256 == sha256_record(clean_evidence): True
  live Lean 4.35.0: status=lean_kernel_verified, accepted=True, lock_match=True (3a0ac4fd9df3b17a567117ae72c8f7de25c2cc19b602f839dc0b27058b70ef0f)
  live recomputed mechanism_receipt_hash exact match: True
  ASCII-only across all 4 Q57 artifacts: True
  In-memory recomputation matches q57_metrics.json bit-for-bit: True

========================================================================
SECTION 6: BIT-LEVEL FEISTEL EXECUTION, GRAPH MATCH & BOTTLENECK
========================================================================
  primary_n32_r2  : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  primary_n64_r2  : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  primary_n64_r6  : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  diag_n32_r2     : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  diag_n64_r2     : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  diag_n64_r6     : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  std_n64_r2      : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  std_n64_r6      : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  primary_n128_r2 : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  primary_n128_r7 : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  diag_n128_r2    : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  diag_n128_r7    : exact=200/200, res_bits=0, changed=200/200, key_dep=200/200
  Primary N=32  R=2: |E_graph|= 56, |E_circuit|= 56, xor_ops= 56, exact_edge_match=True
  Primary N=64  R=2: |E_graph|=112, |E_circuit|=112, xor_ops=112, exact_edge_match=True
  Primary N=64  R=6: |E_graph|=126, |E_circuit|=126, xor_ops=126, exact_edge_match=True
  Primary N=128 R=2: |E_graph|=224, |E_circuit|=224, xor_ops=224, exact_edge_match=True
  Primary N=128 R=7: |E_graph|=254, |E_circuit|=254, xor_ops=254, exact_edge_match=True
  Diag    N=32  R=2: |E_graph|= 72, |E_circuit|= 72, xor_ops= 96, exact_edge_match=True
  Diag    N=64  R=2: |E_graph|=144, |E_circuit|=144, xor_ops=192, exact_edge_match=True
  Diag    N=64  R=6: |E_graph|=189, |E_circuit|=189, xor_ops=252, exact_edge_match=True
  Bit-bottleneck N=32 L=16 off=0 (graph_cut=2): distinct_Ac=2, distinct_A=2, log2_sum=2.00 <= 2 -> ok=True
  Bit-bottleneck N=64 L=32 off=0 (graph_cut=2): distinct_Ac=2, distinct_A=2, log2_sum=2.00 <= 2 -> ok=True
  Bit-bottleneck N=64 L= 8 off=1 (graph_cut=4): distinct_Ac=4, distinct_A=4, log2_sum=4.00 <= 4 -> ok=True
  100-seed shuffle Primary N=64 R=2 L=32: mean=22.03, range=[17,27], mean/mera_max=5.51x >= 3.0x -> ok=True
  100-seed shuffle Primary N=64 R=6 L=32: mean=21.39, range=[16,27], mean/mera_max=3.56x >= 3.0x -> ok=True

========================================================================
FINAL SUMMARY
========================================================================
  0 refutation findings across R1/R2/R3, 10752 exhaustive R_small=2 subregions,
  Q57->EH-11 bridge, 13/13 NumericalTestSpec probes, Lean 4.35.0 custody,
  and 200-trial bit-level Feistel / graph-equivalence / bottleneck checks.
FINAL VERDICT: UNREFUTED
EXIT_CODE=0
```

## Final Verdict

**`UNREFUTED`**
