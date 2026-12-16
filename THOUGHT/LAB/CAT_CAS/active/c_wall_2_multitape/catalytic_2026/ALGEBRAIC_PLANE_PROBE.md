# Algebraic Invariants on the 21 Excluded m=4 Planes

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: algebraic invariants and a compact separator for the 21 excluded 2D planes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite m=4 plane orbit algebra and concrete Ten/B_4*/W_{4,11} controls
Date: 2026-12-16
Replay script: `algebraic_plane_probe.py`
Result JSON: `algebraic_plane_results.json`

## 1. Exact replay

From the repository root with the repository venv Python:

```sh
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/algebraic_plane_probe.py
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/algebraic_plane_probe.py
```

Both commands exit 0 and produce byte-identical stdout and JSON:

- stdout SHA-256: `13d4ce9867ad145c5ab9a92ba05b39304341a48b1435749461dc900fcd489681`
- `algebraic_plane_results.json` SHA-256:
  `0c7f83b89e93a11492f82eda6130af43476a72299b35111d410087bd4598db27`

All artifacts are 7-bit ASCII. The script is pure stdlib Python and reads no
file outside itself at replay time.

## 2. Dataset and exact-label cross-check

The embedded dataset has the 157 canonical admissible two-dimensional orbit
representatives and labeled-kernel masses from the read-only KBQA `d4_audit`
orbit census (`orbits.cpp` output): mass total `74,996,600`, split by the
21-plane plane catalog into 21 excluded orbit classes (mass `35,683,200`) and
136 admissible SAT orbit classes (mass `39,313,400`). Every representative is
locally admissible. The 21 catalog plane spans match the 21 excluded orbit
spans exactly.

Each of the 157 representatives was solved by an independent exact GF(2)
homogeneous-D4 homogeneous-layer solver built inside the probe: 21 UNSAT
classes produced verified bit-exact dual proofs, 136 SAT classes produced
verified full assignments checked against every equation, and there were 0
label mismatches.

Concrete SAT controls: all 961 two-dimensional subspaces of the anchored
locally admissible kernels Ten (dim 6, 651 planes), B_4* (dim 5, 155 planes),
and W_{4,11} (dim 5, 155 planes) are admissible and map to 65 distinct orbit
classes among the 136 SAT classes. All 65 distinct control classes were also
solved exactly in the homogeneous-D4 layer (all SAT). No control plane has
any forbidden word.

## 3. Invariant partitions of the 21 excluded planes

The requested algebraic invariants were computed on all 157 classes:

- Slot-submatrix rank profile: for each nonempty slot subset, the rank of all
  slot vectors from both plane basis words in that subset, histogrammed by
  subset size and rank.
- Minor profile: for each of the three nonzero words, the rank-function profile
  of its five slot vectors (the coordinate-free nonzero-minor/matroid profile),
  sorted over the three words.
- Determinantal sieve: per nonzero word, the top 4-slot determinant bit together
  with independent 2-slot and 3-slot minor counts.
- Pfaffian quadratic form: for slot i, `p_i = u_i wedge v_i` in
  `Lambda^2 F_2^4`, with the Klein quadric `q(p) = p01 p23 + p02 p13 + p03 p12`;
  record span dimension, counts of `q=0`/`q=1` elements, and radical dimension
  of the polar form on the span.
- Linear delta-matroid: the 5x5 alternating matrix `D_ij = B(p_i,p_j)`,
  recorded by `rank(D)`, sorted row-degree profile, feasible-set counts in
  sizes 0, 2, and 4 (nonsingular principal submatrices), and total feasible-set
  parity.
- Compact slot-pair parity: the triple defined in Section 4.

| Invariant | Bad classes | Classes shared with SAT | Bad planes in shared classes |
| --- | ---: | ---: | ---: |
| Slot-submatrix rank profile | 14 | 4 | 8 |
| Minor profile | 3 | 3 | 21 |
| Determinantal sieve | 3 | 3 | 21 |
| Pfaffian Klein quadratic | 4 | 4 | 21 |
| Linear delta-matroid | 14 | 5 | 11 |
| Compact slot-pair parity | 2 | 0 | 0 |

Partition details for the excluded 21:

- Minor profile and determinantal sieve each partition the 21 into three
  classes of sizes 15, 3, 3; all three classes also occur among SAT planes
  (SAT counts 30, 29, 19). They do not separate.
- Pfaffian quadratic form partitions the 21 into `(dim, q1, q0, rad_dim)` types
  `(5,12,20,1):8`, `(4,4,12,2):7`, `(4,6,10,0):5`, `(5,16,16,1):1` where `q0`
  includes the zero vector and `q0 + q1 = 2^dim`; all four types occur among
  SAT planes (SAT counts 3, 6, 5, 2). It does not separate.
- Linear delta-matroid partitions the 21 into 14 types; 5 types (covering 11
  bad planes) also occur among SAT planes; 9 bad-only types cover the remaining
  10 bad planes. It does not separate.
- Slot-submatrix rank profile partitions the 21 into 14 types; 4 types cover
  8 bad planes and also occur among SAT planes; 10 bad-only types cover the
  remaining 13 bad planes. It does not separate.
- Only the compact slot-pair parity condition separates all 21 from the 136
  SAT classes: 2 bad classes and 2 SAT classes with zero overlap.

## 4. Compact separating condition

For a word `w`, let its five slots be the vectors in `F_2^4` given by
`slots4(w) = (a^b^c^d, a, b, c, d)` for the four nibbles of `w`. For distinct
nonzero words `x, y` in a plane, define

```text
e(x,y) = parity of the number of equal pairs among the ten labeled slot
         vectors of x and y (five from x, five from y).
```

Equivalently, with `c_x(v)` the number of slots of `x` equal to `v`,

```text
e(x,y) = sum_v C(c_x(v),2) + sum_v C(c_y(v),2) + sum_v c_x(v) c_y(v)  (mod 2).
```

For a two-dimensional plane `P = {0, x, y, x^y}`, form the three-bit multiset
`{e(x,y), e(x,x^y), e(y,x^y)}`. It is invariant under plane-basis change,
slot permutations, and input `GL(4,2)`, up to permutation of the three bits.

**Condition:** `P` is excluded (homogeneous-D4 UNSAT and catalog excluded)
iff the three-bit multiset is not constant, i.e. the number of one-bits is
1 or 2. The plane is SAT iff the number of one-bits is 0 or 3.

On the 157 embedded orbit classes:

- Excluded 21: 11 have sorted parity triple `(0,0,1)` and 10 have `(0,1,1)`.
- SAT 136: 16 have `(0,0,0)` and 120 have `(1,1,1)`.
- Confusion: TP 21, FN 0, FP 0, TN 136.

All 961 concrete control planes from Ten, B_4*, W_{4,11} satisfy the constant
triple condition (0 false positives).

## 5. Negative controls and symmetry checks

- Inadmissible-word gate: 32 deterministic planes containing a forbidden word
  were all rejected (32/32).
- Symmetry invariance: transforming all 157 representatives by a deterministic
  `GL(4,2)` word action plus an `S_5` slot permutation preserved local
  admissibility, the compact condition, the catalog label, and all five
  invariant profiles (157/157).
- Plane-basis permutation: all six ordered bases of every representative gave
  the same sorted parity triple (157/157).
- Mutated planes: deterministic one-bit mutations of all 157 representatives
  produced 88 admissible planes, each checked by exact D4 solve and compact
  predicate with 0 mismatches; the other 69 mutated planes were rejected as
  inadmissible.
- Pair-parity formula recomputation: 7/7 sampled recomputations matched the
  direct ten-slot list count.
- Exact-D4 solver certificate controls: baseline D4 proof and SAT witness were
  accepted; 4/4 mutated proofs (drop, replace, unsorted full list, out-of-range)
  and 3/3 mutated witnesses (flip bit, padding bit, high variable bit) were
  rejected with reasons recorded in JSON.
- Embedded baseline provenance digests for the 157 orbit representatives, 21
  plane catalog, and anchor columns are recorded in the JSON result:
  `orbit_reps_sha256 600803e3a7d0d7fb9742439ea7f4ac5f97504e07b693d98b5bb97e737a4b1c80`,
  `planes21_sha256 35a8d470e8e961726720843fce1c183a823dbbd4684747f616c0f5afd2f689ce`,
  `anchor_cols_sha256 66e0397c899930d6d19f60df15054432e48ae3d967b8a74ea1693117f7e2061d`.

## 6. Limits

This is finite m=4 plane algebra: the 157 orbit representatives are embedded
from the read-only KBQA `d4_audit` census and the script does not rerun the
group orbit enumeration. The compact pair-parity condition is exact on all 157
embedded orbit classes plus the 961 concrete anchor control planes; no m=5 or
higher-m claim is made. Determinantal, Pfaffian, delta-matroid, minor, and
slot-rank invariants are reported on the same finite plane dataset, with their
SAT overlaps preserved in the JSON. No wall status changes.

## 7. Files

- `catalytic_2026/algebraic_plane_probe.py`: deterministic invariant and
  exact-label probe.
- `catalytic_2026/algebraic_plane_results.json`: full deterministic results,
  partitions, controls, and negative-control receipts.
- `catalytic_2026/ALGEBRAIC_PLANE_PROBE.md`: this report.
