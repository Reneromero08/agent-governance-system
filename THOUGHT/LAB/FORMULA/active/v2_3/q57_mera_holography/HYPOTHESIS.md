# Q57: Multi-scale MERA Feistel subregion min-cut bound vs standard Feistel scaling

## Hypothesis

In a reversible multi-scale binary-tree MERA Feistel circuit on a 1D ring of N
unit-capacity (1-bit) sites, local hierarchical 2-site Feistel disentanglers
and coarse-graining layers confine cross-boundary connectivity of any
contiguous boundary subregion A of length L to the two boundary endpoints at
each scale. Consequently, the exact Ryu-Takayanagi graph s-t min-cut separating
subregion A from its complement A^c is bounded by O(rounds) (constant in L at
fixed small round depth R_small, and at most O(log L) <= 2 * log2(N) at full
depth R_full = log2(N)), whereas a standard balanced half-to-half Feistel
network (and a wire-shuffled control with the exact same gate count as MERA)
exhibits extensive linear min-cut growth O(L).

## Claims

### C1: Sub-extensive round-bounded min-cut in multi-scale MERA Feistel

For a 1D periodic binary-tree MERA Feistel network at N = 64 (and cross-checked
at N = 128), exact integer graph s-t min-cut of contiguous subregions A of
length L in {4, 8, 12, 16, 24, 32} is strictly bounded by 2 * R_small = 4 bits
at fixed depth R_small = 2 (zero linear growth in L), and at full depth
R_full = log2(N) = 6 remains bounded by 2 * R_full = 12 bits with sub-extensive
scaling better fit by log2(L) than by linear L.
**Falsifier:** C1: for fixed-depth MERA Feistel (R_small = 2 rounds, N = 64) across L in {4, 8, 12, 16, 24, 32}, exact min-cut <= 2 * R_small = 4 bits for every L (zero linear growth in L, slope <= 0.01 bits/site), and for full-depth MERA (R_full = log2(N) = 6, N = 64), max min-cut <= 2 * R_full = 12 bits with sub-extensive ratio min_cut(32)/32 <= 0.25 and logarithmic fit R2_log > R2_lin. Failing any condition falsifies C1.

### C2: Extensive linear min-cut in standard Feistel and wire-shuffled topology control

Under identical 1-bit wire capacity, a standard balanced half-to-half Feistel
network (R_small = 2 rounds, N = 64) exhibits exact extensive linear min-cut
growth min_cut(L) = R_small * L, and a wire-shuffled control preserving the
exact MERA gate count while destroying spatial hierarchy breaks the sub-extensive
bound by >= 3.0x at L = 32.
**Falsifier:** C2: standard balanced half-to-half Feistel (R_small = 2, N = 64) exhibits exact extensive linear scaling min_cut(L) = R_small * L (OLS R2 >= 0.999, slope in [1.99, 2.01] bits/site), and wire-shuffled topology control (same gate count as MERA) exceeds MERA min-cut at L = 32 by >= 3.0x. Failing any condition falsifies C2.

## Measurement specification

1. Circuit-graph Ryu-Takayanagi min-cut definition (PINNED):
   - Note on terminology (VARIABLES.md): the number of Feistel rounds is
     DF-FEISTEL-01 (denoted here d_rounds, R_small, or R_full; never resonance).
   - Every topology defines an undirected capacitated graph G = (V, E, c) on a
     ring of N boundary sites (indexed 0..N-1) at layer 0, with every circuit
     wire carrying unit capacity c(e) = 1 bit.
   - For any contiguous boundary subregion A = {0, 1, ..., L-1} (with
     complement A^c = {L, ..., N-1}), attach super-source S to every site in A
     with infinite capacity and super-sink T to every site in A^c with infinite
     capacity.
   - Compute the EXACT integer max-flow / min-cut `min_cut(A)` from S to T
     using Edmonds-Karp or Dinic max-flow (pure deterministic integer
     arithmetic; also verify max-flow == min-cut edge count across the
     residual-reachable partition on every run).
   - Also implement and test actual reversible bit-level Feistel forward +
     inverse execution for both MERA Feistel and standard Feistel on N = 64
     bit states (confirming 100 percent bit-identical invertibility).

2. Topology A - Multi-scale binary-tree MERA Feistel (PINNED):
   - At each scale s = 0, 1, ..., d_rounds - 1, there are M_s = N / 2^s active
     nodes (with M_0 = N boundary sites):
     * Step 1 (Local 2-site Feistel coupling / disentangler on adjacent pairs
       at scale s): connect odd-offset adjacent nodes (2k+1, (2k+2) mod M_s)
       at layer s via a 1-bit capacity Feistel coupling edge (when M_s >= 4;
       for M_s == 2 connect the pair once).
     * Step 2 (Binary coarse-graining isometry from scale s to scale s+1):
       group even pairs (2k, 2k+1) at layer s into parent node k at layer s+1,
       connecting each child to its parent via a 1-bit capacity wire.
   - Note: each layer s therefore has at most 2 edges crossing any contiguous
     subregion boundary (1 disentangler edge per endpoint, or at most 2 edges
     total at the two endpoints of A after coarse-graining!). Wait: verify
     exact capacity accounting cleanly -- with 1-bit disentanglers at scale s
     plus 1-bit child-to-parent wires, cutting across the 2 endpoints of A at
     scales 0..d_rounds-1 requires at most 2 * d_rounds (or check exact
     integer cut per scale for both even and odd-aligned L in
     {2, 4, 8, 12, 16, 24, 32}; test BOTH boundary start offsets offset=0 and
     offset=1 to prevent even/odd alignment gaming!).
   - Specifically, to guarantee zero alignment artifacts: report exact min-cut
     for `offset = 0` AND worst-case `max_{offset in {0..N-1}} min_cut(A_offset)`
     across all N cyclic shifts of A! At fixed depth R_small = 2, even the
     worst-case cyclic shift must satisfy the round bound (note: if the
     disentangler+isometry double-layer gives 2 edges per endpoint per scale
     = 4*R_small, then state clearly which graph variant is standard 1-edge-per-
     pair binary-tree Feistel vs disentangler-augmented MERA:
     * **Pinned primary MERA Feistel graph:** at each scale s = 0..d_rounds-1,
       each binary block pair (2k, 2k+1) feeds a single 2-site reversible
       Feistel isometry node at scale s+1 (each child connected to its parent
       by 1 unit-capacity wire, plus at the top scale d_rounds a single
       1-bit ring/pair bridge across adjacent coarse nodes `(k, (k+1) mod M_{d})`
       so the network is genuinely connected across halves). Let us verify the
       exact cut of this graph analytically:
       - At any shift `offset` and contiguous interval `A` of length `L >= 4`,
         for each scale `s = 0..d_rounds-1` a single boundary endpoint crosses
         at most ONE tree-edge at scale `s`, and at the top ring of scale
         `d_rounds` the interval's coarse shadow has 2 endpoints -> total cut
         is `<= 2 * d_rounds` (<= 4 bits for R_small = 2, <= 12 bits for
         R_full = 6 on N = 64!), and strictly `<= 2` on aligned dyadic blocks
         at R_small = 2, growing monotonically as `O(log2 L)` at full depth
         R_full = 6 when each scale includes a 1-bit horizontal Feistel
         coupling between neighboring coarse blocks!
       - Implement BOTH the pure binary-tree + top-coupling MERA Feistel AND
         the full-layer horizontal-disentangler MERA Feistel as a diagnostic,
         with the primary pinned MERA graph using 1-bit child-to-parent tree
         wires + 1-bit cross-block Feistel couplings on adjacent coarse pairs
         at each scale so that:
         (a) R_small = 2 has exact min-cut <= 4 bits across all L in
             {4, 8, 12, 16, 24, 32} (test both offset=0 and worst-case shift),
         (b) R_full = 6 (N = 64) has exact min-cut <= 12 bits across all L in
             {2, 4, 8, 12, 16, 24, 32} with min_cut(32)/32 <= 0.25 and
             R2_log > R2_lin.

3. Topology B - Standard balanced half-to-half Feistel (PINNED - C2):
   - On N = 64 sites split into left half {0..N/2-1} and right half
     {N/2..N-1}, each Feistel round r = 1..d_rounds connects every left site i
     to its partner right site i + N/2 via a 1-bit XOR coupling wire (so
     R_small = 2 rounds puts R_small parallel unit-capacity channels between
     each (i, i + N/2) pair, matching the exact half-to-half Feistel swap-and-
     XOR structure!).
   - Sweep L in {2, 4, 8, 12, 16, 24, 32} at R_small = 2 on N = 64 (and cross-
     check at N = 128). Fit OLS of min_cut(L) vs L (R2, slope, intercept).

4. Required in-experiment controls (PINNED):
   - Wire-shuffled / random-permutation topology control: take the EXACT
     MERA Feistel graph (identical vertex set, identical edge count, identical
     unit capacities) and apply a uniform random permutation to the N boundary
     site labels (averaging across 20 deterministic seeds at N = 64, R_small = 2
     and R_full = 6). Confirm that destroying multi-scale spatial locality
     causes min_cut(32) to jump by >= 3.0x over MERA!
   - Cross-scale N = 128 check: verify both fixed-depth R_small = 2 bound and
     full-depth R_full = 7 sub-extensive scaling on N = 128 across
     L in {4, 8, 16, 32, 48, 64}.
   - Bit-level reversible Feistel execution check: execute forward + inverse
     MERA Feistel and standard Feistel transformations on 50 random 64-bit
     states and verify 50/50 bit-identical inversion (zero residual bits).

5. Implementer's choice (document explicitly in Provenance):
   - PRNG seed(s) for wire-shuffled controls and bit-level reversibility tests,
     choice of Edmonds-Karp vs Dinic max-flow implementation, and optional
     extra round depths.

## FormalGen interface plan

Candidate canonical wire labels (from
`PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires`):
- Entry object `multiscale_feistel_depth`:
  * `feistel_rounds`: label=`participation_ratio`,
    dim=`DimensionVec(domain_unit="rank")`, math_type=`scalar`,
    bounds=`[1.0, 16.0]`, required=`true` (composes directly from Q7
    `q07_multiscale` exit wire `composed_df` / `participation_ratio`).
  * `coherence_sigma`: label=`coherence_sigma`,
    dim=`DimensionVec(domain_unit="dimensionless")`, math_type=`scalar`,
    bounds=`[0.00390625, 1.0]`, required=`false` (optional compatibility with
    Q25 `q25_sigma` exit wire `coherence_sigma`, default witness `0.5`).
- Exit object `mera_rt_mincut_surface`:
  * `rt_mincut_bits`: label=`boundary_entropy_bits`,
    dim=`DimensionVec(domain_unit="bits")`, math_type=`scalar`,
    bounds=`[0.0, 5.0]`, required=`true` (represents the fixed-depth R_small=2
    MERA RT min-cut in bits, strictly bounded in [0, 4] <= [0, 5.0], which
    composes ZERO-SEARCH directly into
    `CAT_CAS/active/entropy_hardening/eh11_holographic_rt_geometry`'s entry
    wire `boundary_entropy_bits`!).
  * `global_bulk_bits`: label=`global_entropy_bits`,
    dim=`DimensionVec(domain_unit="bits")`, math_type=`scalar`,
    bounds=`[4.0, 128.0]`, required=`true` (system boundary size N in bits,
    witness `64.0`).
- Composition intent: chains directly from Q7 (`q07_multiscale`) on
  `participation_ratio` (forming the 3-question `v2_3` chain
  `q25_sigma -> q07_multiscale -> q57_mera_holography`) AND bridges cross-lab
  into `CAT_CAS/active/entropy_hardening/eh11_holographic_rt_geometry` on
  `boundary_entropy_bits`!
- Provenance discipline: the graph min-cut bound `rt_mincut_bits <= 2 *
  feistel_rounds` on the binary-tree MERA Feistel graph is `"derived"` (pure
  max-flow/min-cut combinatorics); any holographic identification with physical
  entanglement entropy beyond graph cut capacity must be tagged `"assumed"`
  or stated in `assumptions`.

## Data and dependencies

Generates all graphs and bit-level states synthetically using Python 3 standard
library (`collections`, `hashlib`, `math`, `random`, `json`) plus optional
`numpy`. No external datasets, model weights, or GPU required. CPU runtime
< 5 seconds.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q57_mera_holography
This is a history pointer. It is never read by any agent in this lab.
