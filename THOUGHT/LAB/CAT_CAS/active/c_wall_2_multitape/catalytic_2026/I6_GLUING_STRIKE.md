# I1..I5 -> I6/I7 Global-Gluing Strike (C-Wall 3)

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: C-Wall 3 I1..I5 -> I6/I7 exact global dual-gluing census and motif compilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite peeled m=4 readout systems and finite m=5 homogeneous layer; calibration only
Date: 2026-12-16
Replay script: `i6_gluing_strike.py`
Result JSON: `i6_gluing_results.json`
C99 solver: `i6_exact_solver.c`

## 1. Exact replay

From the repository root with the repository venv Python:

```sh
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/i6_gluing_strike.py
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/i6_gluing_strike.py
```

The script compiles `i6_exact_solver.c` with
`gcc -std=c99 -O2 -Wall -Wextra -Werror` into
`THOUGHT/LAB/CAT_CAS/experiments/_scratch/i6_strike/` (inside `THOUGHT/LAB`,
no `/tmp` or `/dev/shm` scratch), runs all checks deterministically, rewrites
`i6_gluing_results.json` with sorted JSON keys, and prints a deterministic
summary. The replay takes about 3 minutes. Both `-B -W error` and `-B -O -W error`
produce byte-identical stdout and JSON.

Final digests (normal and `-O` replay identical):
- stdout SHA-256: `e0b7868f5ef5eda2a2ef407a13d116ce08b6f012b0d8fde23e5cec88cf20cf6f`
- `i6_gluing_results.json` SHA-256:
  `27a080e361d73cebaac1a29433804d4c50e05be1f56a4f0bf660c7ff73adf5ba`

All new source, documentation, and data artifacts are 7-bit ASCII: this report,
the Python driver, the C solver, and the JSON result.

## 2. Anchor audit and s=10 / 2-block-gauge reconciliation

The driver independently audits the read-only peer anchors before generating
fresh tuples:

| Anchor | Scope | Verified facts |
| --- | --- | --- |
| `Ten.lean` | parsed directly from source | 4 readout blocks `[1,2,4,8]`, `[16,32,64,128]`, `[17,34,72,140]`, `[256,512,132,200]`; readout terms `[15,20,16,26,17]`, max ANF degree 4; all 16,384 states exact 0 errors; kernel dim 6, 0 forbidden words, I1..I5 clear; exact full-system SAT rank 3454; SAT tables independently replayed over all 16,384 states by Python. |
| `A10_QUAD30_FLOOR` | direct exact check | s=10, kernel dim 6 (63 nonzero words), 6 forbidden words all of 5-slot support; I1..I4 clear, I5 fails; quad kills per gauge `[6,6,6,6,6]` (total 30); exact full-system UNSAT rank 3466. |
| `A11` | direct exact check | s=11, kernel dim 5 (31 nonzero words), 0 forbidden words, I1..I5 pass; exact full-system UNSAT rank 6968; reduced-system raw dual proof 2485 equations verified bit-exact and inclusion-minimal; full 5-slot raw proof 3202 equations verified bit-exact with x=15 multiplicity 1; minimal Hamming-ball radius 4 with 1503-equation core. |
| `PURE_I6` (`s11_pure_i6_all9_zero_s11`) | direct exact check | s=11, kernel dim 5, 0 forbidden words; all local B1..B4/A2..A4/C1/C2 counts 0 on this audit; exact full-system UNSAT rank 6968; reduced raw proof 2671 equations verified/inclusion-minimal; minimal Hamming-ball radius 3 with a 35-equation core. |
| `B4_STAR` | direct exact check | s=11, I1..I5 clear; exact full-system SAT rank 6968; SAT tables independently replayed over all 32,768 states by Python. |
| `W4_11` (`W_{4,11}`) | direct exact check | s=11, I1..I5 clear and local B1..B4/A2..A4/C1/C2 counts 0; exact full-system SAT rank 6968; SAT tables independently replayed over all 32,768 states by Python. |
| `I7` (`M5_S14_I7_COLS`) | direct homogeneous-layer check | m=5, s=14, kernel dim 11 with 2047/2047 nonzero words obstruction-free; homogeneous D=5 system 10,010 variables, 9,626 equations, rank 8100, inconsistent; raw dual proof 2959 equations verified bit-exact and inclusion-minimal (nullity 1); L-degree histogram `{1:1719, 2:1153, 3:83, 4:3, 5:1}`. |

**s=10 / 2-block gauge reconciliation.** `Ten.lean` already supplies an exact
SAT s=10 map in the same 2-identity-block normalization
`A1=[1,2,4,8]`, `A2=[16,32,64,128]` and passes I1..I5 with 0 quad kills.
`A10_QUAD30_FLOOR` fails I5 with its 6 forbidden 5-slot kernel words and has
6 quad kills per gauge (30 total) across all five gauges, but those kills are
properties of that single witness, not a wall of the 2-block gauge. Under I3,
the 2-block gauge is WLOG for s >= 8. The earlier wording in
`moonshot_core/TREE_LEDGER.md` that called s=10 a 2-block boundary or claimed
escaping s=10 requires breaking the gauge was therefore inaccurate and has
been corrected in place; the bounded Z3 probe recorded in the lab only returned
`unknown`, not a wall proof. The real gap is the global dual-gluing obstruction
visible when I1..I5 pass. Note that the `local_m4_audit` JSON counters are
Wave-36C1 `B1..B4/A2..A4/C1/C2` classes, not the Compass I1..I5 labels: for
A10 those counters show `B4=6`, while the I1..I4 clear / I5 failure statement
comes from the kernel forbidden-word check (6 support-5 words, no support<=4
words).

## 3. Frozen deterministic census (s=10 vs s=11)

Generator:
- `s=11`: fresh deterministic greedy 5-dimensional admissible kernel sampling
  in the 30,525-word I5-free set, then exact gauge-fixing to
  `A1=[1,2,4,8]`, `A2=[16,32,64,128]`.
- `s=10`: fresh deterministic `GL(4,2) x S_5` symmetry-orbit draws of the
  admissible 6-dimensional kernel from `Ten.lean`, then the same exact gauge
  fixing. This is not a sampling shortcut: the finite coverage in
  `learning_from_contradictions/REPORT.md` puts all admissible 6-spaces in one
  orbit, so random rejection from the raw matrix space would be infeasible and
  would only reproduce this orbit. Draws are checked for novelty against each
  other and against all anchor matrices.

The balanced train/held-out split is assigned by deterministic SHA-256 ranking
of the tuple identity **before any solver call or dual-proof inspection**.
Frozen split manifest SHA-256:
`851a5054114cd54989653b811e89e4c9363b4273d48066e9bf356ec1a3144103`.

| Split | n | SAT | UNSAT | UNSAT rate |
| --- | ---: | ---: | ---: | ---: |
| s=10 train | 16 | 16 | 0 | 0.0000 |
| s=10 held-out | 16 | 16 | 0 | 0.0000 |
| s=10 total | 32 | 32 | 0 | 0.0000 |
| s=11 train | 32 | 5 | 27 | 0.84375 |
| s=11 held-out | 32 | 4 | 28 | 0.8750 |
| s=11 total | 64 | 9 | 55 | 0.859375 |

Labels come from the exact C99 GF(2) solver on the full arbitrary-readout
system (four unknown truth tables per tuple, equations for all x=1..15 and all
r in F_2^s). Every SAT label is independently verified in Python on all
16*2^s states by reconstructing f_0 and checking the full equation. Every UNSAT
label (all 55, both train and held-out) is independently verified in Python by
extracting a dual proof from the C solver and checking bit-exact LHS xor = 0,
RHS xor = 1. There are 32/32 SAT at s=10 and 9/64 SAT at s=11, so all 41
generated SAT tuples are verified SAT, all 55 generated UNSAT tuples are
proof-verified UNSAT, and 0 I5-free UNSAT tuples were observed at s=10 versus
55/64 at s=11. This finite census is consistent with s=10 being solved in the
peeled model and the global gap opening at s=11; it is not a population theorem.

## 4. Raw proofs and minimised cores

Every train UNSAT tuple plus the two m=4 anomaly anchors gives 29 train cores
(A11, PURE_I6, and 27 fresh s=11 train UNSAT tuples).

- Full reduced-system raw proofs: all 29 verified bit-exact and certified
  inclusion-minimal circuits (nullity 1 after restricted equation-rank check).
  Fresh raw proof sizes range from 1675 to 2991 equations. A11 has 2485;
  PURE_I6 has 2671. A11's full 5-slot proof has 3202 equations with x=15
  multiplicity 1, matching the prior record.
- Graded Hamming-ball cores: for each train core the minimal radius R such that
  a dual proof exists in a translated Hamming ball of radius R was found by
  exact ball-restricted solves. Observed minimal radii across the 29 train
  cores are `[3, 4]`: 5 cores have radius 3 (PURE_I6 plus four fresh cores)
  and 24 have radius 4 (A11 plus 23 fresh cores). Every minimal
  radius core is verified bit-exact and inclusion-minimal. A11 needs radius 4
  with 1503 equations; PURE_I6 needs radius 3 with 35 equations.
- Homogeneous degree-4 layer cores: the natural raw proof on the homogeneous
  D=4 system has 162 equations for A11 and 219 for PURE_I6; deterministic
  seeded order search compresses them to 82 and 40-equation circuits (nullity
  1). Fresh train cores compress to sizes 22..192 (natural raw sizes 113..340).
  A11 L-degree histogram `{1:39, 2:38, 3:4, 4:1}`; PURE_I6
  `{1:16, 2:19, 3:4, 4:1}`. For I7 m=5 the 2959-equation raw D=5 proof is
  already an inclusion-minimal circuit and passes the input GL(5) homogeneous
  symmetry-lift check. I7 is anchor-audit/core-minimality/symmetry-lift scope,
  not part of the m=4 held-out motif scoring.

The target constraint in the homogeneous layer is the degree-m coefficient
of AND_m(x), so m=4 is forced by the model; the extracted cores are
train-witnessed dual even-covers of that layer. No I6 witness, fixed radius, or
fixed forbidden pattern is written into the solver or the ball-radius motif
compiler; the homogeneous degree-4 candidate is a human-supplied template
evaluated without train-fitted parameters.

## 5. Candidate motifs and held-out scoring

Motif candidates: the ball-radius candidates `M_ball_R3` and `M_ball_R4` are
compiled from train-core minimal radii only (`R*=4`; observed train radii
`{3,4}`). The fresh train cores alone also give observed radii `[3,4]` with
maximum 4, so the radius selection does not depend on the two anomaly anchors.
The homogeneous D=4 candidate `M_homog_Dm` is a human-supplied homogeneous
degree-m template instantiated at the model-forced degree m=4 and evaluated
without any train-fitted parameter. Every ball-motif positive on train,
held-out, and all-split evaluations is backed by an extracted proof verified
bit-exact in Python: 10 unique positives for `M_ball_R3`, 54 for `M_ball_R4`;
the homogeneous positives (55 unique) are likewise bit-exact verified.

Held-out metrics (positives = held-out UNSAT, negatives = held-out SAT):

| Motif | Held-out TP | FP | TN | FN | Precision | Recall | Controls false kill | All-split SAT false kill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_ball_R3` | 6 | 0 | 20 | 22 | 1.0 | 0.214286 | 0 | 0 |
| `M_ball_R4` (`R*`) | 27 | 0 | 20 | 1 | 1.0 | 0.964286 | 0 | 0 |
| `M_homog_Dm` | 28 | 0 | 20 | 0 | 1.0 | 1.000000 | 0 | 0 |

Train metrics match the expected separation: `M_ball_R3` recalls 4/27 train
UNSAT; `M_ball_R4` recalls 27/27; `M_homog_Dm` recalls 27/27; all three have
0 false kills on all 21 train SAT and on all 41 generated SAT tuples plus the
three verified SAT controls (`Ten`, `B4*`, `W_{4,11}`). The single held-out
false negative of `M_ball_R4` is `s11_053`; it is caught by `M_homog_Dm`.
This is an honest finite held-out observation: the ball-radius motif selected
on train (R*=4) overfits one held-out UNSAT tuple, while the degree-m
homogeneous gluing motif has perfect held-out recall and precision on this
sample and matches all 99 checked labels (55 fresh UNSAT, 41 fresh SAT, and the
3 verified SAT controls). The ball detector is logically sound on SAT tuples
because any restricted dual proof is a full dual proof; the homogeneous layer
is tested as a candidate motif rather than claimed as a proved universal
equivalence for arbitrary readout degree.

## 6. Negative controls and symmetry lift

- Local-only control (predict UNSAT iff the 16-bit kernel contains a local
  support<=5 forbidden word, i.e. I1..I5 failure): held-out recall 0.0,
  precision undefined (0 predictions), 0 false kills. On all 96 fresh I5-free
  tuples it predicts SAT, so local word tests alone cannot see the I6 obstruct.
- Corrupted/shuffled-proof control: for four distinct minimised cores (A11,
  PURE_I6 and two fresh train cores), drop one equation, add one zero-RHS
  equation, or swap r labels between two points with distinct x/r; 12/12
  corrupted proofs are rejected by the independent bit-exact verifier.
- Verifier boundary control: valid baselines accepted 2/2; duplicates,
  out-of-range x/r points, over-radius restriction, shuffled r labels and
  transplanted A11 proof on PURE_I6 are all rejected (13/13 bogus inputs).
- Symmetry-lift audit: 9/9 checks pass, covering translation of the r ball
  center (counted), slot permutation + GL(4,2) input basis + gauge re-fix on
  A11, PURE_I6, B4*, W_4_11 and Ten with both motif predictors evaluated
  unconditionally, residual high-bit GL(3) target changes on A11 and W_4_11
  with both predictors evaluated, and I7 homogeneous D5 under input GL(5).
  SAT/UNSAT labels and motif labels are invariant in all tested transforms.

## 7. Autonomy accounting

Human-supplied:
- the finite peeled five-shift readout model, solver, verifier, generator
  schema, seed/sample sizes, frozen split rule, scoring metrics, negative
  controls, and symmetry group;
- the two candidate **motif template families**: translation-lifted
  Hamming-ball dual shells and the homogeneous total-degree-m ANF gluing layer.
  The degree m=4 is forced by the target AND_4 polynomial degree.

Automatically extracted from train cores only:
- raw dual proofs, inclusion-minimal circuit certificates, minimal ball radii
  and the selected radius R*=4, homogeneous compact cores and L-degree
  histograms;
- the ball-radius candidates consume train-core-derived radii only; the
  homogeneous D=4 candidate is a fixed human-supplied template with no fitted
  parameter, evaluated on train/held-out without refitting;
- fresh tuple labels and extracted proofs are deterministic verifier outputs;
  held-out labels are never used for motif fitting. No hand-coded I6 witness,
  fixed radius, forbidden pattern, or held-out label was supplied.

Honest limit: both motif template families are human-supplied; only the ball
radii, cores, and verifier outputs are extracted. If a strict reading counts
the template family as the motif, the autonomy criterion from
`COMPASS_BRIDGE_MEMO.md` fails; Loop-2 autonomous Move-B coupling synthesis
outside supplied schema remains OPEN (see `NEON-20261216045501.md`). No wall
crossing, asymptotic separation, or external blind transfer is claimed.

- Remaining limits include finite sample size, symmetry-orbit s=10 draws,
  the one held-out ball-radius false negative, human-supplied template
  families, and anchor-level (not held-out-scoring) I7 treatment.

## 8. Files

- `catalytic_2026/i6_gluing_strike.py`: deterministic generator, audit, solver
  driver, motif compiler, scoring and JSON writer.
- `catalytic_2026/i6_exact_solver.c`: exact C99 GF(2) solver with full/ball
  modes, verified SAT tables and optional dual-proof extraction.
- `catalytic_2026/i6_gluing_results.json`: full deterministic result record
  (all census tuples, split, labels, anchors, cores, motif scores, controls).
- `moonshot_core/TREE_LEDGER.md`: s=10 / 2-block-gauge wording corrected in
  place.
