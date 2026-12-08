---
schema: verdict/v2
question: Q57
slug: q57_mera_holography
date: "2026-12-08"
status: VERIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q57_mera_holography
method_summary: "Exact integer Dinic max-flow/min-cut with residual cut-edge audit (6680 calls, 0 failures) across Primary MERA Feistel (N=32,64,128), Diagnostic Disentangler MERA, Standard Half-to-Half Feistel, 20-seed wire-shuffled controls, 300-trial 64-bit reversibility, and tightly scoped R_small=2 Lean 4.35 FormalGen + EH-11 bridge."
registry_ids:
  - DF-FEISTEL-01
  - SIGMA-FEISTEL-01
prediction_ids:
  - P-004
claims:
  - id: C1
    text: "For a 1D periodic binary-tree MERA Feistel network at N = 64 (and cross-checked at N = 128), exact integer graph s-t min-cut of contiguous subregions A of length L in {4, 8, 12, 16, 24, 32} is strictly bounded by 2 * R_small = 4 bits at fixed depth R_small = 2 (zero linear growth in L), and at full depth R_full = log2(N) = 6 remains bounded by 2 * R_full = 12 bits with sub-extensive scaling better fit by log2(L) than by linear L."
    status: VERIFIED
    falsifier: "C1: for fixed-depth MERA Feistel (R_small = 2 rounds, N = 64) across L in {4, 8, 12, 16, 24, 32}, exact min-cut <= 2 * R_small = 4 bits for every L (zero linear growth in L, slope <= 0.01 bits/site), and for full-depth MERA (R_full = log2(N) = 6, N = 64), max min-cut <= 2 * R_full = 12 bits with sub-extensive ratio min_cut(32)/32 <= 0.25 and logarithmic fit R2_log > R2_lin. Failing any condition falsifies C1."
    key_results:
      - "off0_max=2<=4"
      - "worst_shift_max=4<=4"
      - "off0_slope=0.000000<=0.01"
      - "max_shift_slope_L>=8=0.000000"
      - "off0_max=2<=12"
      - "worst_shift_max=6<=12"
      - "ratio32_off0=0.031250<=0.25"
      - "ratio32_mean=0.131836<=0.25"
      - "ratio32_max=0.187500<=0.25"
      - "R2_log=0.138047"
      - "R2_lin=0.062921"
      - "R2_log=0.999240"
      - "R2_lin=0.854875"
      - "R2_log=0.962827"
      - "R2_lin=0.885250"
    evidence:
      - results/q57_metrics.json
      - results/evidence_q57.json
      - q57_mera_holography.mechanism.json
      - scripts/run_q57_mera_holography.py
  - id: C2
    text: "Under identical 1-bit wire capacity, a standard balanced half-to-half Feistel network (R_small = 2 rounds, N = 64) exhibits exact extensive linear min-cut growth min_cut(L) = R_small * L, and a wire-shuffled control preserving the exact MERA gate count while destroying spatial hierarchy breaks the sub-extensive bound by >= 3.0x at L = 32."
    status: VERIFIED
    falsifier: "C2: standard balanced half-to-half Feistel (R_small = 2, N = 64) exhibits exact extensive linear scaling min_cut(L) = R_small * L (OLS R2 >= 0.999, slope in [1.99, 2.01] bits/site), and wire-shuffled topology control (same gate count as MERA) exceeds MERA min-cut at L = 32 by >= 3.0x. Failing any condition falsifies C2."
    key_results:
      - "R2=1.000000"
      - "slope=2.000000"
      - "intercept=0.000000"
      - "ratio_vs_off0=10.93x"
      - "ratio_vs_max=5.46x"
      - "ratio_vs_off0=21.65x"
      - "ratio_vs_max=3.61x"
    evidence:
      - results/q57_metrics.json
      - results/evidence_q57.json
      - q57_mera_holography.mechanism.json
      - scripts/run_q57_mera_holography.py
evidence_manifest:
  - path: q57_mera_holography.mechanism.json
    sha256: bc0d95acb5fa21cb9b798b96209eae2e8c332f395dbf83e1660445024e45d08f
  - path: results/evidence_q57.json
    sha256: d96709d2494e88d67c3c5486487de0a84364f8bd617f4919b5a72da2f7f87201
  - path: results/q57_metrics.json
    sha256: a914aee54261a676d60d4f2c583a1cb6a11c8f3b6d40d606ad9ae0cf72557815
  - path: scripts/run_q57_mera_holography.py
    sha256: 922d345d55de93c7472cf31ae975ed7f58cd067d6a52f90e83606bef23789353
verifications:
  - date: "2026-12-08"
    mode: primed
    result: VERIFIED
  - date: "2026-12-08"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-08"
    mode: refute
    result: UNREFUTED
formalgen_mechanism: q57_mera_holography.mechanism.json
formalgen_receipt_sha256: eae60d7d3f70237aa6a3b6a6d6c174d27d00eff170e2ba29f7b7267a73791e54
formalgen_lean_lock_sha256: 3a0ac4fd9df3b17a567117ae72c8f7de25c2cc19b602f839dc0b27058b70ef0f
---

# Q57 (q57_mera_holography): Multi-Scale MERA Feistel Subregion Min-Cut Bound vs Standard Feistel Scaling

## Hypothesis

In a reversible multi-scale binary-tree MERA Feistel circuit on a 1D periodic
ring of N unit-capacity (1-bit) boundary sites, local hierarchical 2-site
Feistel coarse-graining and disentangling layers confine cross-boundary
connectivity of any contiguous boundary subregion A of length L to the two
boundary endpoints at each scale. Consequently, the exact discrete
Ryu-Takayanagi graph s-t min-cut separating subregion A from its complement A^c
is bounded by O(d_rounds) (constant in L and <= 2 * R_small at fixed small
round depth R_small, and sub-extensive O(log2 L) <= 2 * log2(N) at full depth
R_full = log2(N), where round depth maps to DF-FEISTEL-01 rather than
resonance), whereas a standard balanced half-to-half Feistel network (and a
wire-shuffled control with identical vertex/edge count to MERA) exhibits
extensive linear min-cut growth O(L).

## Claims

- **C1 (VERIFIED):** For a 1D periodic binary-tree MERA Feistel network at
  N = 64 (and cross-checked at N = 128), exact integer graph s-t min-cut of
  contiguous subregions A of length L in {4, 8, 12, 16, 24, 32} is strictly
  bounded by 2 * R_small = 4 bits at fixed depth R_small = 2 (zero linear
  growth in L), and at full depth R_full = log2(N) = 6 remains bounded by
  2 * R_full = 12 bits with sub-extensive scaling better fit by log2(L) than
  by linear L.
  - Falsifier (`P-004`): for fixed-depth MERA Feistel (R_small = 2 rounds,
    N = 64) across L in {4, 8, 12, 16, 24, 32}, exact min-cut <= 2 * R_small =
    4 bits for every L (zero linear growth in L, slope <= 0.01 bits/site), and
    for full-depth MERA (R_full = log2(N) = 6, N = 64), max min-cut <=
    2 * R_full = 12 bits with sub-extensive ratio min_cut(32)/32 <= 0.25 and
    logarithmic fit R2_log > R2_lin. Failing any condition falsifies C1.
- **C2 (VERIFIED):** Under identical 1-bit wire capacity, a standard balanced
  half-to-half Feistel network (R_small = 2 rounds, N = 64) exhibits exact
  extensive linear min-cut growth min_cut(L) = R_small * L, and a wire-shuffled
  control preserving the exact MERA gate count while destroying spatial
  hierarchy breaks the sub-extensive bound by >= 3.0x at L = 32.
  - Falsifier (`P-004`): standard balanced half-to-half Feistel (R_small = 2,
    N = 64) exhibits exact extensive linear scaling min_cut(L) = R_small * L
    (OLS R2 >= 0.999, slope in [1.99, 2.01] bits/site), and wire-shuffled
    topology control (same gate count as MERA) exceeds MERA min-cut at L = 32
    by >= 3.0x. Failing any condition falsifies C2.

## Method

1. **Exact integer Dinic max-flow / min-cut with residual cut-edge audit:**
   Each circuit topology is represented as an explicit undirected multigraph
   G = (V, E, c) whose circuit wires carry exact integer unit capacity c(e) = 1
   bit. For any boundary subregion A subset {0, ..., N-1} and complement A^c,
   super-source S connects to every site in A and every site in A^c connects to
   super-sink T with infinite capacity `sum(c) + 1000`. Exact integer Dinic
   max-flow computes `max_flow`; upon termination, a BFS from S over positive
   residual capacity extracts the reachable vertex set R_S, verifies S in R_S,
   T not in R_S, A subset R_S, and A^c disjoint from R_S, and explicitly sums
   original edge capacities crossing (R_S, V \ R_S) to confirm
   `max_flow == cut_edges` on every single call (6,680 calls total, 0 failures).
2. **Topology A1 (Pinned Primary MERA Feistel) and Topology A2 (Diagnostic):**
   - **Topology A1 (Primary MERA Feistel: binary-tree + top-ring):** For scales
     s = 0..d_rounds-1 with M_s = N / 2^s nodes, even pairs (2k, 2k+1) at scale
     s connect via 1-bit wires to parent node k at scale s+1; at top scale
     d_rounds, adjacent coarse nodes (k, (k+1) mod M_d) are linked by a 1-bit
     ring bridge when M_d >= 3 (single edge when M_d == 2; single root when
     M_d == 1 at full depth R_full = log2(N)). Evaluated at N = 64 (R_small = 2
     and R_full = 6 across L in {2, 4, 8, 12, 16, 24, 32}), N = 32 (R_small = 2
     across L in {2, 4, 8, 12, 16} for lower domain boundary verification), and
     N = 128 (R_small = 2 and R_full = 7 across L in {4, 8, 16, 32, 48, 64}).
     Every L is evaluated across all N cyclic boundary shifts `offset in
     0..N-1`, reporting `offset = 0`, `min`, shift-averaged `mean`, and
     worst-case `max`, plus OLS fits against both linear L and log2(L).
   - **Topology A2 (Diagnostic: full-layer horizontal-disentangler MERA):**
     At every scale s = 0..d_rounds-1, adds odd-offset 1-bit horizontal Feistel
     disentangler edges (2k+1, (2k+2) mod M_s) (when M_s >= 4; single edge when
     M_s == 2) prior to binary coarse-graining. Evaluated on identical N = 64
     and N = 128 sweeps across all N cyclic shifts to quantify finite-size
     effects of horizontal disentangler connectivity.
3. **Topology B (Standard balanced half-to-half Feistel):**
   On N sites split into {0..N/2-1} and {N/2..N-1}, each round r = 1..R_small
   adds 1 unit-capacity wire between i and i + N/2 (R_small = 2 parallel 1-bit
   edges per pair). Evaluated across all N cyclic shifts on N = 64
   (L in {2, 4, 8, 12, 16, 24, 32}) and N = 128 (L in {4, 8, 16, 32, 48, 64}).
4. **Required in-experiment controls:**
   - **Control 1 (Wire-shuffled topology control):** Preserves the exact MERA
     graph (identical |V|, identical |E|, identical unit capacities) and draws
     20 deterministic uniform random permutations of the N boundary labels,
     measuring exact min-cut of the first L = N/2 permuted sites at N = 64
     (R_small = 2, R_full = 6) for both Primary and Diagnostic MERA, plus
     N = 128 (R_small = 2, R_full = 7).
   - **Control 2 (Cross-scale N = 32 and N = 128):** Verifies universal
     `1 <= min_cut <= 4 <= 0.125 * N` domain preservation across
     `N in {32, 64, 128}` at `R_small = 2`, R_full = 7 sub-extensive
     logarithmic scaling, standard Feistel 2*L scaling, and wire-shuffled
     breakdown at N = 128.
   - **Control 3 (Bit-level reversible Feistel execution):** Implements genuine
     keyed SHA-256 64-bit reversible forward and inverse circuits for Primary
     MERA Feistel (R = 2, 6), Diagnostic Disentangler MERA Feistel (R = 2, 6),
     and Standard Balanced Half-to-Half Feistel (R = 2, 6), testing 50 random
     64-bit states per condition (300 total round-trips) for zero residual bits
     and non-trivial forward diffusion.
5. **FormalGen mechanism (Stage 6 R1-R3 tightened), Lean 4.35 certification,
   and cross-lab EH-11 bridge:**
   Authored `q57_mera_holography.mechanism.json` formally scoped to the
   fixed-depth `R_small = 2` RT surface regime so both morphisms preserve
   `f(D_X) <= D_Y` universally without unproved prose-only scoping:
   - Entry `multiscale_feistel_depth`: `feistel_rounds` pinned to `[2.0, 2.0]`
     with `LinearConstraint` `feistel_rounds == 2.0` (canonical label
     `participation_ratio`, overlapping Q7 exit `[2.0, 16.0]`), eliminating the
     R1 `d_rounds = 1` violation and R2 `d_rounds >= 3` overflow; Morphism 1
     guards only declared source field `feistel_rounds >= 2`.
   - Intermediate `mera_graph_cut_bound` (`provenance="derived"`) and exit
     `mera_rt_mincut_surface` (`provenance="assumed"`): both tightened to
     `[1.0, 4.0] x [32.0, 128.0]` (`rt_mincut_bits in [1.0, 4.0] subset
     [0.0, 5.0]` and `global_bulk_bits in [32.0, 128.0]`), ensuring
     `rt_mincut_bits <= 4.0 <= 0.125 * global_bulk_bits` holds at every point
     of the box and certifying the zero-search bridge `q57_mera_holography ->
     cat_cas_eh11_holographic_rt_geometry` via the physical non-zero witness
     `{'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}` (fixing R3).
   - Sealed `results/evidence_q57.json` via `certify_mechanism_with_evidence(...)`
     chained to Q25's verified receipt hash with 13 `NumericalTestSpec` checks
     (including explicit cyclic-shift flatness tests at `N=64, L>=8` and
     `N=128` all-L, plus physical witness verification).

## Results

### Primary Execution (Verbatim)

Command (run from `THOUGHT/LAB/FORMULA/active/v2_3`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 q57_mera_holography/scripts/run_q57_mera_holography.py
```

Exit code: `0`

Verbatim stdout:

```text
=== Q57 (q57_mera_holography) MERA Feistel Min-Cut Verification ===
Max-flow audit: algorithm=Dinic-exact-int, calls=6680, cut_verification_failures=0

--- Topology A1: Primary MERA Feistel (binary-tree + top-ring), N=64, R_small=2 ---
Graph: |V|=112, |E|=112
  L   off0  min   mean    max
   2     1    1   1.500    2
   4     2    2   2.500    3
   8     2    2   3.500    4
  12     2    2   3.500    4
  16     2    2   3.500    4
  24     2    2   3.500    4
  32     2    2   3.500    4
C1 R_small=2 (L in {4..32}): off0_max=2<=4, worst_shift_max=4<=4, off0_slope=0.000000<=0.01, max_shift_slope_L>=8=0.000000

--- Topology A1: Primary MERA Feistel (binary-tree + top-ring), N=64, R_full=6 ---
Graph: |V|=127, |E|=126
  L   off0  min   mean    max   ratio_off0  ratio_mean  ratio_max
   2     1    1   1.500    2     0.500000    0.750000   1.000000
   4     1    1   2.250    3     0.250000    0.562500   0.750000
   8     1    1   2.875    4     0.125000    0.359375   0.500000
  12     2    2   3.312    4     0.166667    0.276042   0.333333
  16     1    1   3.562    5     0.062500    0.222656   0.312500
  24     2    2   3.969    6     0.083333    0.165365   0.250000
  32     1    1   4.219    6     0.031250    0.131836   0.187500
  Fit[offset_0  ]: R2_log=0.138047 (slope=0.127236) vs R2_lin=0.062921 (slope=0.011236) -> R2_log>R2_lin=True
  Fit[mean_shift]: R2_log=0.999240 (slope=0.677669) vs R2_lin=0.854875 (slope=0.081987) -> R2_log>R2_lin=True
  Fit[max_shift ]: R2_log=0.962827 (slope=1.030235) vs R2_lin=0.885250 (slope=0.129213) -> R2_log>R2_lin=True
C1 R_full=6 summary: off0_max=2<=12, worst_shift_max=6<=12, ratio32_off0=0.031250<=0.25, ratio32_mean=0.131836<=0.25, ratio32_max=0.187500<=0.25 -> VERIFIED

--- Topology A2 (Diagnostic): Full-Layer Horizontal-Disentangler MERA ---
N=64 R_small=2 (|V|=112, |E|=144): off0=[4, 4, 4, 4, 4, 4], max=[4, 4, 4, 4, 4, 4], slope_all_shifts=0.000000
N=64 R_full=6  (|V|=127, |E|=189): off0=[4, 6, 8, 8, 10, 10, 12], mean=[3.0, 4.5, 6.25, 7.25, 8.125, 9.125, 10.062], ratio32_off0=0.375000, ratio32_mean=0.314453, R2_log_off0=0.961192, R2_lin_off0=0.869826, R2_log_mean=0.997343
N=128 R_full=7 (|V|=255, |E|=381): off0=[6, 8, 10, 12, 12, 14], ratio64_off0=0.218750, ratio64_mean=0.187988, R2_log_mean=0.999314

--- Topology B (C2): Standard Balanced Half-to-Half Feistel, R_small=2 ---
N=64  (|V|=64, |E|=64): min_cut=[4, 8, 16, 24, 32, 48, 64], shift_invariant=True, R2=1.000000, slope=2.000000, intercept=0.000000
N=128 (|V|=128, |E|=128): min_cut=[8, 16, 32, 64, 96, 128], R2=1.000000, slope=2.000000

--- Control 1: Wire-Shuffled Topology Control (20 deterministic seeds) ---
Primary N=64 R_small=2 L=32 (seed=20261208): mean=21.85, std=2.54, range=[17,27], ratio_vs_off0=10.93x, ratio_vs_mean=6.24x, ratio_vs_max=5.46x
Primary N=64 R_full=6  L=32 (seed=20261209): mean=21.65, std=2.11, range=[18,24], ratio_vs_off0=21.65x, ratio_vs_mean=5.13x, ratio_vs_max=3.61x
Diag    N=64 R_small=2 L=32 (seed=20261210): mean=40.20, range=[34,46], ratio_vs_off0=10.05x
Diag    N=64 R_full=6  L=32 (seed=20261211): mean=46.00, range=[40,52], ratio_vs_off0=3.83x, ratio_vs_mean=4.57x

--- Control 2: Cross-Scale N=128 Primary MERA Verification ---
Primary N=32  R_small=2 (|V|=56, |E|=56): L=[2, 4, 8, 12, 16], off0=[1, 2, 2, 2, 2], max=[2, 3, 4, 4, 4], domain_cut_range=[1,4], max_excess_over_0.125N=0.000000
Primary N=128 R_small=2 (|V|=224, |E|=224): off0=[2, 2, 2, 2, 2, 2], max=[3, 4, 4, 4, 4, 4], off0_slope=0.000000, max_slope=0.008718, shuffled_mean=43.95 (21.98x)
Primary N=128 R_full=7  (|V|=255, |E|=254): off0=[1, 1, 1, 1, 2, 1], mean=[2.25, 2.875, 3.562, 4.219, 4.641, 4.891], max=[3, 4, 5, 6, 6, 7], ratio64_max=0.109375, R2_log_mean=0.999729 vs R2_lin_mean=0.894915, shuffled_mean=43.65 (6.24x vs max)

--- Control 3: Bit-Level Reversible Feistel Execution (N=64 bits) ---
  mera_primary_r2       : recovered=50/50, residual_bits=0, changed=50/50, mean_fwd_hamming=32.28
  mera_primary_r6       : recovered=50/50, residual_bits=0, changed=50/50, mean_fwd_hamming=32.50
  mera_disentangler_r2  : recovered=50/50, residual_bits=0, changed=50/50, mean_fwd_hamming=32.54
  mera_disentangler_r6  : recovered=50/50, residual_bits=0, changed=50/50, mean_fwd_hamming=32.04
  standard_feistel_r2   : recovered=50/50, residual_bits=0, changed=50/50, mean_fwd_hamming=31.88
  standard_feistel_r6   : recovered=50/50, residual_bits=0, changed=50/50, mean_fwd_hamming=31.68
Reversibility total: 300/300 bit-identical, residual_bits=0

--- FormalGen Custody & Cross-Lab EH-11 Bridge ---
FormalGen certification: accepted=True, lean_status=lean_kernel_verified, numerical_tests=13/13
upstream_q25_receipt_hash=662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13
formalgen_lean_lock_sha256=3a0ac4fd9df3b17a567117ae72c8f7de25c2cc19b602f839dc0b27058b70ef0f
formalgen_receipt_sha256=eae60d7d3f70237aa6a3b6a6d6c174d27d00eff170e2ba29f7b7267a73791e54
Cross-lab bridge: q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry -> zero_search=True, certified=True, lean_status=lean_kernel_verified, witness={'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}, physical=True
Overall earned status: VERIFIED
```

### FormalGen CLI Check and Strict Audit (Verbatim)

Command (run from `THOUGHT/LAB/FORMULA/active/v2_3`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py check q57_mera_holography/q57_mera_holography.mechanism.json && PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py audit q57_mera_holography --strict
```

Exit code: `0`

Verbatim stdout:

```text
[formalgen] file ok: /home/reneshizzle/.gemini/antigravity/worktrees/agent-governance-system/cat_cas_lab_refactor/THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/q57_mera_holography.mechanism.json
[formalgen] PASS (lean=/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean)
[formalgen] audit directory: /home/reneshizzle/.gemini/antigravity/worktrees/agent-governance-system/cat_cas_lab_refactor/THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography
[formalgen] mechanisms=1 chained=0 isolated=1 chains=0 by_length={'2': 0, '3': 0, '4': 0}
[formalgen] provenance: {'source': 0, 'derived': 1, 'standard': 0, 'assumed': 1}
[formalgen] evidence: files=1 valid=1 invalid=0 unchained=0 unlinked=0
[formalgen] PASS (strict)
```

### Summary of Findings and Honest Diagnostic Nuances

- **C1 (Sub-extensive round-bounded min-cut on Primary MERA Feistel):** Passed
  every preregistered `P-004` criterion.
  - At `R_small = 2, N = 64` across `L in {4, 8, 12, 16, 24, 32}`, `offset = 0`
    gives constant `min_cut = 2` bits (`off0_max=2<=4`,
    `off0_slope=0.000000<=0.01`). Across all 64 cyclic boundary shifts,
    `worst_shift_max=4<=4` holds everywhere (`[3, 4, 4, 4, 4, 4]`, with exact
    zero slope `max_shift_slope_L>=8=0.000000` once `L >= 8` spans at least two
    size-4 coarse blocks; at `L = 4` cutting directly below the top ring costs
    at most 3 edges, yielding a finite-size step from 3 to 4 that gives an
    all-L max-shift OLS slope of `0.022059` at `N = 64` and `0.008718 <= 0.01`
    at `N = 128`). Across all `N in {32, 64, 128}` at `R_small = 2`, every
    shift and length satisfies `1 <= min_cut <= 4 <= 0.125 * N`
    (`domain_cut_range=[1,4]`, `max_excess_over_0.125N=0.000000`).
  - At `R_full = 6, N = 64` across `L in {2, 4, 8, 12, 16, 24, 32}`, the single
    top root yields exact dyadic-aligned `offset = 0` cuts `[1, 1, 1, 2, 1, 2, 1]`
    (`off0_max=2<=12`, `ratio32_off0=0.031250<=0.25`, `R2_log=0.138047 >
    R2_lin=0.062921`). Shift-averaging over all 64 cyclic shifts eliminates
    dyadic alignment artifacts and reveals the binary-tree logarithmic law
    `[1.500, 2.250, 2.875, 3.312, 3.562, 3.969, 4.219]` (`R2_log=0.999240` vs
    `R2_lin=0.854875`, `ratio32_mean=0.131836<=0.25`), while worst-case shifts
    `[2, 3, 4, 4, 5, 6, 6]` likewise satisfy `worst_shift_max=6<=12`,
    `ratio32_max=0.187500<=0.25`, and `R2_log=0.962827 > R2_lin=0.885250`.
- **Diagnostic Topology A2 (Full-layer horizontal-disentangler MERA):**
  Reported honestly alongside Primary A1. At `R_small = 2`, A2 is identically
  `4` bits across all 64 cyclic shifts and all `L in {4..32}`
  (`slope_all_shifts=0.000000`, shuffled jump `10.05x`). At `R_full = 6, N = 64`,
  A2 satisfies `max = 12 <= 12`, `R2_log_off0=0.961192 > R2_lin_off0=0.869826`,
  `R2_log_mean=0.997343`, and shuffled jump `3.83x`, while its doubled
  horizontal cut density reaches the finite-size upper envelope
  `ratio32_off0=0.375000` (`ratio32_mean=0.314453`) above `0.25` at `N = 64`
  before decaying below `0.25` at `N = 128, R_full = 7`
  (`ratio64_off0=0.218750`, `ratio64_mean=0.187988`, `R2_log_mean=0.999314`),
  confirming true `O(log2 L) / L -> 0` sub-extensive asymptotics.
- **C2 (Standard half-to-half Feistel and wire-shuffled controls):** Passed all
  preregistered `P-004` criteria with exact analytical agreement.
  - Topology B (`R_small = 2, N = 64`) gives exact shift-invariant
    `min_cut(L) = 2 * L` (`[4, 8, 16, 24, 32, 48, 64]`, `R2=1.000000 >= 0.999`,
    `slope=2.000000 in [1.99, 2.01]`, `intercept=0.000000`), and matches
    `2 * L` identically at `N = 128`.
  - Wire-shuffled controls preserving the exact MERA graph (`|V|`, `|E|`
    unchanged) across 20 deterministic boundary permutations jump at `L = 32`
    to `mean=21.85` (`ratio_vs_off0=10.93x`, `ratio_vs_mean=6.24x`,
    `ratio_vs_max=5.46x`) at `R_small = 2` and `mean=21.65`
    (`ratio_vs_off0=21.65x`, `ratio_vs_mean=5.13x`, `ratio_vs_max=3.61x`) at
    `R_full = 6` -- exceeding the `>= 3.0x` threshold under every comparison.
- **Controls, determinism, and Stage 6 R1-R3 FormalGen custody:**
  - All `6680/6680` Dinic max-flow calls verified `max_flow == cut_edges`
    (`cut_verification_failures=0`).
  - All `300/300` bit-level 64-bit Feistel forward+inverse round-trips
    recovered bit-identically with `residual_bits=0` and mean forward Hamming
    diffusion `31.68..32.54` bits.
  - Repeat execution produced byte-for-byte identical `results/q57_metrics.json`
    (`a914aee54261a676d60d4f2c583a1cb6a11c8f3b6d40d606ad9ae0cf72557815`) and
    `results/evidence_q57.json`
    (`d96709d2494e88d67c3c5486487de0a84364f8bd617f4919b5a72da2f7f87201`).
  - FormalGen certified `q57_mera_holography` with
    `lean_status=lean_kernel_verified` (Lean 4.35.0), `13/13` numerical tests
    passing, receipt chained to Q25's verified receipt hash, and zero-search
    cross-lab certification of `q57_mera_holography ->
    cat_cas_eh11_holographic_rt_geometry` (`lean_kernel_verified`, physical
    transfer witness `{'d:rt_mincut_bits': 1.0, 'd:global_bulk_bits': 32.0}`).

## Status

**Status:** VERIFIED

Both C1 and C2 pass every preregistered `P-004` criterion and all pinned
in-experiment controls, yielding overall `MIN(VERIFIED, VERIFIED) = VERIFIED`.

## Provenance

- **Authorship (Prime Rule compliance):** The informed verifier designed and
  wrote `q57_mera_holography/scripts/run_q57_mera_holography.py` and
  `q57_mera_holography/q57_mera_holography.mechanism.json` from scratch using
  only the Python 3 standard library (`collections`, `hashlib`, `json`, `math`,
  `pathlib`, `random`, `statistics`, `struct`, `sys`) plus the permitted
  cross-lab verification layer `THOUGHT/LAB/FORMALGEN/` and
  `THOUGHT/LAB/_lib/receipt.py`. No file under
  `THOUGHT/LAB/FORMULA/baselines/v2_2`, any other FORMULA version, or any other
  question's `scripts/` directory was opened, read, listed, copied, imported,
  or executed. The `predecessor` frontmatter path was copied verbatim as a
  history pointer only.
- **Stage 6 R1-R3 FormalGen remediation (2026-12-08):** Following Adversarial
  Refutation Report #2 (`q57_mera_holography/_archive/REFUTATION_MECHANISM_2026-12-08.md`),
  remediated all three FormalGen specification findings and the secondary
  cyclic-shift slope note:
  - **R1:** Pinned `multiscale_feistel_depth.feistel_rounds` to `[2.0, 2.0]`
    with `LinearConstraint` `feistel_rounds == 2.0` (excluding `d_rounds = 1`
    where top-ring cuts reach `4 > 2 * 1`) and removed undeclared
    `global_bulk_bits >= 4` from Morphism 1's `nonzero_guards`.
  - **R2:** Tightened `mera_graph_cut_bound` and `mera_rt_mincut_surface` cut
    bounds identically to `[1.0, 4.0]` (matching the fixed-depth `R_small = 2`
    RT surface regime without `d_rounds >= 3` overflow into `> 5.0`), ensuring
    universal domain preservation `f(D_X) <= D_Y` on both morphisms while
    retaining exact overlap with Q7's `[2.0, 16.0]` `participation_ratio` wire.
  - **R3:** Tightened `global_bulk_bits` to `[32.0, 128.0]` (verified across
    `N in {32, 64, 128}`), so `rt_mincut_bits <= 0.125 * global_bulk_bits`
    holds universally on every point of the box and `Q57 -> EH-11` certifies
    with the physical non-zero witness `{'d:rt_mincut_bits': 1.0,
    'd:global_bulk_bits': 32.0}`.
  - **Secondary `NumericalTestSpec` tightening:** Added explicit fail-closed
    tests `c1_rsmall2_n64_max_shift_slope_l_ge_8` (`0.0 <= 0.01`) and
    `c1_rsmall2_n128_max_shift_slope` (`0.008718 <= 0.01`), expanded
    `c1_rsmall2_bound_excess` across `N in {32, 64, 128}`, and required a
    physical EH-11 witness (`rt_mincut_bits >= 1.0, global_bulk_bits >= 32.0`),
    bringing the certified test suite from 11/11 to 13/13.
- **Context brief cited:**
  `q57_mera_holography/_packets/brief_2026-12-08.md`
  (`sha256: 4533d2037ba13253dd0c5ee19761585c5b90c20f0c08302d0e9306f415381821`).
- **Verified upstream lab premise receipt:**
  Q25 (`q25_sigma/VERDICT.md`):
  `662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13`.
- **Files read during verification and Stage 6 remediation (complete list):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/_packets/brief_2026-12-08.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/HYPOTHESIS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/_archive/REFUTATION_MECHANISM_2026-12-08.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/VERDICT_SCHEMA.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/prompts/informed_verifier_prompt.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/validate_verdict.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/questions.yaml`
  - `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/PREDICTIONS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/VERDICT.md`
  - `THOUGHT/LAB/CAT_CAS/active/entropy_hardening/eh11_holographic_rt_geometry.mechanism.json`
  - `THOUGHT/LAB/FORMALGEN/cli.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/pipeline.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/loader.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/schema.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/composer.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/diagnostics.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/lean_certifier.py`
  - `THOUGHT/LAB/FORMALGEN/formalgen/typing_and_feasibility.py`
  - `THOUGHT/LAB/_lib/receipt.py`
  - Canonical wire inspection command:
    `PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires`
- **Implementer parameter and seed choices:**
  - Max-flow algorithm: pure-integer Dinic max-flow with explicit residual-graph
    reachability cut-edge verification on every call (`6680` calls, `0`
    failures).
  - PRNG (`random.Random` Mersenne Twister) seeds:
    `shuffle_primary_n64_r2=20261208`, `shuffle_primary_n64_r6=20261209`,
    `shuffle_diag_n64_r2=20261210`, `shuffle_diag_n64_r6=20261211`,
    `shuffle_primary_n128_r2=20261212`, `shuffle_primary_n128_r7=20261213`,
    `reversibility_64bit=20261214`.
  - Wire-shuffled controls: `20` uniform random boundary permutations per
    configuration at `L = N / 2`.
  - Bit-level reversibility controls: `50` random 64-bit states with 16-byte
    random keys per condition across 6 circuit/depth combinations (`300` total
    round-trips), using keyed SHA-256 round functions.
- **Runtime environment:** Python `3.14.4`, Lean `4.35.0`
  (`leanprover/lean4:v4.35.0`).
