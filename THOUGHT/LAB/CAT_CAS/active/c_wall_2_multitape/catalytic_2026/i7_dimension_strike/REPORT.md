# I7 m=5 Dimension Strike: Inclusion-Minimal 2D Homogeneous-D5 Witness

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: inclusion-minimal 2D homogeneous total-degree-5 kernel witness inside I7
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite m=5 homogeneous D=5 coefficient systems; no unrestricted Boolean or wall claim
Date: 2026-12-16
Replay script: `i7_dimension_probe.py`
C99 solver: `i7_d5_solver.c`
Result JSON: `i7_dimension_results.json`

## 1. Exact replay

From the repository root with the repository venv Python:

```sh
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/i7_dimension_strike/i7_dimension_probe.py
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/i7_dimension_strike/i7_dimension_probe.py
```

The probe compiles `i7_d5_solver.c` with
`gcc -std=c99 -O2 -Wall -Wextra -Werror` into
`THOUGHT/LAB/CAT_CAS/experiments/_scratch/i7_dimension_strike/` (repo-local
disk scratch only; no `/tmp` or `/dev/shm` scratch). Both runs exit 0 and
produce byte-identical stdout and JSON:

- stdout SHA-256: `16d2cedc8536aa4f1c88ff0b5e8f214044a33792f52c87b5ebdff88fee9cbe6f`
- `i7_dimension_results.json` SHA-256:
  `20ad3952bb32d9168b1c4aa367b96f387290f3068094030233c9564ec0b49960`

All new artifacts are 7-bit ASCII.

## 2. Scope separation

Every SAT/UNSAT label in this report is the exact GF(2) linear consistency
result of the **homogeneous total-degree-5 coefficient system** built from the
25-column m=5 kernel model. It is **not** labelled or claimed as full
unrestricted Boolean readout solvability. A homogeneous-D5 UNSAT proof is a
bit-exact contradiction in that homogeneous layer; no unrestricted Boolean,
wall-crossing, or asymptotic claim is extracted. This distinction is stored
explicitly in the JSON under `scope_note` and `scope_separation`.

## 3. I7 anchor audit

Embedded columns `M5_S14_I7` have 25 columns of rank 14, kernel dimension 11
and 2,047 nonzero kernel words. All 2,047 words pass the local admissibility
gate (0 forbidden words). The deterministic C99 sparse GF(2) solver plus the
independent Python equation verifier give:

| Quantity | Value |
| --- | ---: |
| Kernel dimension | 11 |
| Nonzero kernel words | 2,047 |
| Forbidden local words | 0 |
| Homogeneous D5 variables | 10,010 |
| Homogeneous D5 equations | 9,626 |
| Solver pivots | 8,100 |
| Dependencies | 1,526 |
| Status | UNSAT |
| Verified dual proof equations | 3,105 |
| Proof L-degree histogram | `{1:1728, 2:1258, 3:117, 4:1, 5:1}` |

The proof is bit-exact: the XOR of its 3,105 raw equation rows is zero and
the XOR of their RHS labels is one, independently recomputed in Python. This
proof is not claimed to be inclusion-minimal; its 3,105 equations differ from
the earlier 2,959-equation minimal I7 proof because of deterministic solver
pivot order. Both are valid dual proofs for equivalent homogeneous-D5 systems
up to column-basis/monomial indexing (the earlier i6 driver uses lexicographic
monomial indexing; this probe's C/Python pair uses colex rank).

## 4. Inclusion-minimal 2D K* inside I7

Search rule: form the 23 I7 kernel words of Hamming weight 7, sort them
numerically, test their lexicographic pairs with the homogeneous-D5 solver
quiet/no-proof mode, and stop at the first UNSAT pair. The search tested 54
pairs; pair 54 is a 2-dimensional locally admissible subspace K*:

```text
K* = span{0x73802, 0x889811},  third nonzero word 0x8fa013
```

K* is a 2-dimensional locally admissible subspace of the I7 kernel.

- Homogeneous D5 status: UNSAT.
- System: `s=23`, 168,245 variables, 64,631 equations, 64,591 pivots,
  40 dependencies, maximum sparse row length 2,954.
- Verified dual proof: 303 equations, digest
  `8d3bfa23e211b38320a6723ee6bb3cfc3a512ce086d3043f21e9355d612dc9e8`,
  L-degree histogram `{1:54, 2:152, 3:85, 4:11, 5:1}`; Python independently
  verified XOR of equation rows = 0 and XOR of RHS labels = 1.
- Proof minimality is not claimed; only bit-exact dual-proof validity is.

Every proper subspace of the 2D space K* is homogeneous-D5 SAT, verified with
explicit witnesses checked against every equation:

| Proper subspace | Kernel word | s | Rows | Status | Witness rows verified |
| --- | --- | ---: | ---: | --- | ---: |
| Zero subspace | none | 25 | 89,376 | SAT | 89,376 |
| Line u | `0x73802` | 24 | 76,251 | SAT | 76,251 |
| Line v | `0x889811` | 24 | 76,251 | SAT | 76,251 |
| Line u^v | `0x8fa013` | 24 | 76,251 | SAT | 76,251 |

Therefore I7 contains a 2D homogeneous-D5 bad plane; it does not need a 3D
or higher-dimensional subspace to witness failure, and K* is inclusion-minimal
because every proper subspace (zero plus all three lines) is SAT. This is a
single witness, not an enumeration of all 2D subspaces of I7, and it does not
rule out a 1D obstruction elsewhere in I7.

## 5. Fresh deterministic m=5 locally admissible kernels

Fresh kernels were drawn from the full 25-bit word space by a deterministic
SHA-256 counter RNG with greedy rejection of every forbidden word in the new
coset. All generated kernels are locally admissible; every label has an
independently verified certificate in Python.

| Family | Dimension | Samples | SAT | UNSAT |
| --- | ---: | ---: | ---: | ---: |
| Dense admissible draws (`i7_fresh_m5_d2_v1`, `i7_fresh_m5_d3_v1`) | 2 / 3 | 6 + 2 | 0 | 8 |
| Sparse admissible draws, weight <= 7 (`i7_fresh_m5_d2_sparse_v1`) | 2 | 6 | 3 | 3 |
| Total | | 14 | 3 | 11 |

All 3 SAT samples have verified assignments over all 64,631 equations; all 11
UNSAT samples have verified bit-exact dual proofs. This finite sample is not a
population frequency claim.

## 6. Controls and negative controls

- I7 SAT 2D plane control `span{0x100021, 0x800084}`: homogeneous-D5 SAT,
  witness verified over all 64,631 equations.
- Local forbidden-word control `0x21`: rejected by the local admissibility gate
  (forbidden word); its homogeneous-D5 system is UNSAT with a verified
  40-equation bit-exact dual proof (kept as a separate local-gate control, not
  part of the admissible kernel set).
- Symmetry lift `GL(5,2) x S_6`: columns `[17,10,4,23,9]` and slot permutation
  `[4,1,5,0,2,3]` map K* to `[0x190280a, 0xe066f8]`, still locally admissible
  and homogeneous-D5 UNSAT with a verified 828-equation proof; all three
  transformed lines are SAT with verified witnesses.
- Corrupted-proof control: dropping, replacing, unsorting the full proof, or
  appending an out-of-range equation ID to the K* proof is rejected in 4/4
  variants (rejection booleans and reasons recorded in JSON).
- Corrupted-witness control: flipping bit 0, truncating, using a correct-length
  non-hex string, or setting a padding bit beyond the variable count is
  rejected in 4/4 variants (accepted/rejected booleans and reasons recorded in
  JSON).
- Forbidden-word gate: 32 deterministic locally forbidden 1D kernels were all
  rejected (32/32).
- Certificate checks are independent: C99 solves linear systems and emits raw
  proofs/witnesses; Python rebuilds columns/equations and checks XOR or
  assignment consistency directly.

## 7. Limits

- Homogeneous total-degree-5 layer only; full unrestricted Boolean
  solvability is not verified and is not claimed for any label.
- K* is one inclusion-minimal 2D witness found by a deterministic weight-7
  search; no exhaustive enumeration of all 2D subspaces of I7 is claimed.
- Proper-subspace SAT verification covers all subspaces of the 2D K* only.
- Fresh kernels are finite deterministic samples at dimensions 2 and 3 with
  two draw families; no population or asymptotic law follows.
- The C solver and Python verifier share the mathematical equation definition
  but independently implement solving versus bit-exact certificate checking.
- No wall status changes; all walls remain OPEN.

## 8. Files

- `catalytic_2026/i7_dimension_strike/i7_d5_solver.c`: deterministic C99 sparse
  GF(2) homogeneous-D5 solver with proof-DAG and assignment-witness output.
- `catalytic_2026/i7_dimension_strike/i7_dimension_probe.py`: deterministic
  pure-stdlib Python driver, fresh kernel generator, independent equation
  certificate verifier, controls, and JSON writer.
- `catalytic_2026/i7_dimension_strike/i7_dimension_results.json`: full
  results including K* proof IDs and verification receipts.
- `catalytic_2026/i7_dimension_strike/REPORT.md`: this report.
- `catalytic_2026/i7_dimension_strike/README.md`: short directory index.
