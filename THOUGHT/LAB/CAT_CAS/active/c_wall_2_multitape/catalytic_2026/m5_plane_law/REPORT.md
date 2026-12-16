# m=5 Plane Law: Blind Held-Out Census and Chunk-Pencil Rank Saturation

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: blind held-out m=5 plane law census and the general-m chunk-pencil
             rank-saturation obstruction candidate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite homogeneous total-degree-5 linear layer only; no unrestricted
              Boolean solvability, wall crossing, or asymptotic claim
Date: 2026-12-16

## 1. Exact replay

From the repository root with the repository venv Python:

```sh
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m5_plane_law/m5_plane_law_probe.py
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m5_plane_law/m5_plane_law_probe.py
```

Both commands exit 0 and produce byte-identical stdout and JSON:

- stdout SHA-256: `fe61f292d716c4eac2518f33b4bbfe1e3a3149b6d8245128fdc702d4bcd0e81a`
- `m5_plane_law_results.json` SHA-256:
  `d3b5bf85fb9ae886369a54648a492ceed13e48a4a344d86df19553c97b7e5bdb`

All new artifacts are 7-bit ASCII. The probe is pure stdlib Python and reuses
the committed C99 `i7_d5_solver.c` plus the committed independent Python
verifiers in `i7_dimension_probe.py`, and committed `algebraic_plane_probe.py`
data. It reads no KBQA audit file.

## 2. Frozen inputs and blind protocol

The 64-class held-out manifest was frozen before any held-out solver or law
scoring. Its SHA-256 is
`e08f532469b68c8486ae50be98abdb0e8cd26a2bdb869e5d7a41134b04b1921e`.
It has 32 dense and 32 sparse (weight <= 7) fresh locally admissible planes,
all distinct under `GL(5,2) x S6`, and excludes the 13 published classes
(12 fresh 2D planes plus `K*`). The probe verifies the manifest digest,
admissibility, canonical orbit keys, distinctness, and published-class
exclusion before solving.

The four candidate laws were frozen before held-out scoring in
`candidate_laws.json` (SHA-256
`792978cd920ba58e28d7fead22987743810e058c1ed398dbddb2dfd32375842f`):

1. `m5_naive_6slot_equal_pair_parity`: carry the m=4 equal-pair parity rule
   directly to the six slots; predict UNSAT iff the sorted pair-parity triple
   is not constant.
2. `m5_zero_slot_reduced_5slot_parity_or_det`: predict UNSAT if det(sU+tV) is
   nonzero; else if a common zero slot exists, delete it and use the five-slot
   equal-pair parity triple; else SAT.
3. `m5_pencil_det_nonzero`: predict UNSAT iff the 5x5 chunk-matrix pencil
   determinant det(sU+tV) is not the zero polynomial over F2.
4. `m5_pencil_rank_saturation` (primary): let `z` be the number of slot
   positions in `{0,...,5}` where all three plane words have zero slot vector;
   let `normal_rank(U+sV)` be the generic rank over F2(s,t) of the 5x5
   chunk-matrix pencil; predict UNSAT iff `normal_rank == 5 - z`.

A separate 6-plane non-blind supplemental validation manifest
(`validation_manifest.json`, SHA-256
`6a10ef309b7f67147572b29e9792b0fe930b609a42a9d49e256b657a9597eee2`)
was added after held-out scoring to exercise zero-slot rank-4 and rank-2
branches and separate the candidate laws; it is explicitly not part of the
blind held-out manifest. Freeze ordering is self-attested in session by these
hashes and file creation order; no external timestamp or notarization is
claimed.

## 3. Blind held-out results

All 64 held-out planes were solved exactly in the homogeneous total-degree-5
GF(2) linear layer (`s=23`, 168,245 variables, 64,631 equations). Labels are
30 UNSAT and 34 SAT. Every SAT witness was independently checked against all
64,631 equations; every UNSAT certificate was independently checked as a
bit-exact dual proof with XOR of selected equation rows zero and XOR of RHS
labels one. Proof sizes range from 64 to 2,924 equations (total 31,271; 30
distinct proof digests); all 34 SAT witness rows verified over 64,631 rows.

| Candidate law | TP | FN | FP | TN | errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| `m5_naive_6slot_equal_pair_parity` | 23 | 7 | 23 | 11 | 30 |
| `m5_zero_slot_reduced_5slot_parity_or_det` | 30 | 0 | 0 | 34 | 0 |
| `m5_pencil_det_nonzero` | 30 | 0 | 0 | 34 | 0 |
| `m5_pencil_rank_saturation` | 30 | 0 | 0 | 34 | 0 |

Primary-law branch census on held-out: `z0_nr5:30` (all UNSAT),
`z0_nr4:32` (all SAT), `z0_nr3:1` (SAT), `z1_nr3:1` (SAT). The frozen held-out
census happened to contain no `z=1, normal_rank=4` UNSAT plane, so the last
three candidate laws tie on held-out; this is recorded honestly.

The non-blind 6-plane supplemental branch-validation set (3 UNSAT, 3 SAT;
branches `z1_nr4:3`, `z1_nr3:2`, `z2_nr2:1`) separates them: primary
rank-saturation scores TP=3, FN=0, FP=0, TN=3 (0 errors), while the
determinant-only law scores TP=0, FN=3, FP=0, TN=3 (3 errors), and the naive
and reduced-parity laws each score 2 errors. All 6 supplemental certificates
were also independently solved and verified.

## 4. General-m obstruction law and m=4/m=3 mechanism

For a word `w` in F2^(m*m), write its `m` chunks of `m` bits as
`c_0,...,c_{m-1}` and its `m+1` slots as `(sum_j c_j, c_0,...,c_{m-1})`.
The `m x m` chunk-matrix pencil of a plane `span(u,v)` is `sU + tV` with
rows given by the chunks of `u` and `v`. The observed rank-saturation law is:

```text
D_m UNSAT  <=>  normal_rank_F2(s,t)(sU + tV) = m - z
```

where `z` is the number of slot positions at which all three plane words
(`u`, `v`, `u^v`) have zero slot vector. The inequality `normal_rank <= m-z`
is structural: permuting the `m+1` zero-sum slots acts by invertible left
multiplication on the chunk matrix, and the `z` common zero slots force `z`
rank drops; the law says obstruction occurs exactly when the pencil attains
this maximal allowed rank. Normal rank is computed exactly by evaluating the
pencil at six distinct GF(256) points: every nonzero `r x r` minor has degree
at most `r <= 5` in the affine parameter, so it cannot vanish at all six
points.

At `m=4`, every admissible plane has all-word matrices singular at the three
F2 points, so `det(sU+tV)` is divisible by `s t(s+t)` and is either zero or a
nonzero quartic `s t(s+t)(a s + b t)`. On all 157 embedded orbit classes,
the compact five-slot equal-pair parity triple is nonconstant (bad patterns
`(0,0,1)` 11 classes and `(0,1,1)` 10 classes) exactly when this determinant
is nonzero; the constant SAT patterns `(0,0,0)` and `(1,1,1)` have determinant
zero. Thus the compact parity law is the combinatorial shadow of the
pencil-determinant obstruction on the m=4 admissible census, and nonconstant
parity forces homogeneous-D4 inconsistency through the verified determinant
obstruction (all 21 exact D4 proofs verified). A uniform symbolic proof of the
general implication for all m is not claimed; the exact D4/D5 labels and
certificates are finite verified evidence.

Back-checks in the probe:

- `m=3`: enumerated 133 admissible words and 1,036 admissible 2D planes;
  exact D3 solves give 1,036 SAT / 0 UNSAT; four-slot parity triples are all
  constant `(0,0,0)`; rank saturation predicts 0 UNSAT (vacuously satisfied).
- `m=4`: all 157 embedded orbit classes (21 excluded, 136 SAT, mass
  `74,996,600`) re-solved exactly with the committed D4 solver, 0 mismatch;
  compact parity and rank saturation both score TP=21, FN=0, FP=0, TN=136.
  All 961 concrete 2D subspaces of `Ten` (651), `B_4*` (155), and `W_{4,11}`
  (155) were exact-solved, all SAT, and both laws have 0 false positives.
- `m=5`: held-out rank saturation TP=30, FN=0, FP=0, TN=34; the 6-plane
  non-blind branch validation adds TP=3, FN=0, FP=0, TN=3 as above.

## 5. Exploratory literature and proof-structure findings

Exploratory development tests (not replayed by the deterministic probe) found:

- Slot-derived symmetric/Gram/equality/intersection/wedge matrices and
  combinatorial slot-feasibility delta-matroids produced no matches to the
  Noble-Williams six-element exceptional families `D1`, `D2`, `D3` under
  twist-plus-permutation equivalence; those binary F2 candidates cannot match
  the stated non-skew/non-symmetric representability obstructions, and no
  compact Noble-Williams separator was found.
- Fano `X(D)` circuit-parity features from those binary delta-matroids gave no
  low-cardinality exact separator for m=5, and on the 157 m=4 classes none
  beat the compact parity/pencil determinant separator.
- Direct D5 proof/witness extraction confirmed large mixed L-degree dual
  proofs (degrees 1 through 5) without a simple proof-weight-only separator;
  the separating structure found was the chunk-pencil determinant and its
  rank-saturation refinement.

The primary rank-saturation law is empirically supported on the m=3, m=4, and
m=5 finite datasets here; it is not claimed as a proved theorem for all m or
as unrestricted Boolean solvability.

## 6. Negative controls

- Mutated dual proofs: 6/6 rejected with exact reasons (`not_strictly_sorted`,
  `out_of_range_id`, and `lhs_nonzero` for added/dropped/replaced sorted
  in-range nonzero-RHS0 equations).
- Mutated SAT witnesses: 6/6 rejected with exact reasons (`equation_failed`,
  `invalid_hex`, `length_mismatch`, `nonzero_padding_bits`).
- Symmetry/basis invariance: all 64 held-out planes pass deterministic
  `GL(5,2) x S6` transform invariance and all 384 plane-basis permutation
  checks; one transformed UNSAT and one transformed SAT plane were re-solved
  and their certificates verified. Inadmissible-word gate: 32/32 forbidden
  words rejected with clean isolated admissible partners.
- Solver source and binary SHA-256 and metadata (`ROWS=64631`,
  `NVARS=168245`, `DIM=2`, `S=23`) are checked against the independent Python
  equation-count definition and recorded in JSON.

## 7. Limits

- Homogeneous total-degree-5 linear layer only; no unrestricted Boolean or
  wall-crossing claim is made for any SAT/UNSAT label.
- The general-m rank-saturation law is a finite empirically verified
  algebraic law on these datasets, not a proved theorem for all m.
- The frozen held-out set contains no `z=1, normal_rank=4` UNSAT plane, so
  three candidates tie on held-out; the non-blind supplemental 6-plane set is
  reported separately and is not held-out evidence.
- Freeze ordering is self-attested in-session by SHA-256 hashes and file
  creation order; no external timestamp or notarization is claimed.
- Exact D4/D5 labels are linear-layer consistency results; the committed
  solvers and Python equation verifiers share the mathematical equation
  definition but independently implement solving versus certificate checking.
- No wall status changes; all walls remain OPEN.

## Next step

carrier: catalytic_tape
geometry: finite homogeneous-D5 plane algebra and GF(2) matrix pencils
tape-native loop: held-out plane census -> independent certificate check -> law scoring -> board handoff
repro: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m5_plane_law/m5_plane_law_probe.py
hardware dependency: none
