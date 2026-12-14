# Can the reader tell where it lost the answer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples

**Yes, given exact linear observation maps.** The reader can
distinguish four cases before collecting another sample. The test
takes the question, the stored summary, the raw measurement operator
and the catalogue of legal probes. These operators are known. Inferring
them from experience is still open.

This follows the last question in *The Geometry of Knowability* and
the distinction between representation, access, computation and
operation in *The Wall*. It uses the [first sine sign](../asking_for_one_sign/REPORT.md)
as a decision that leaves other information unresolved.

## A four-reading example

Take an arbitrary real harmonic response through degree four. Four
readings at ±π/3 and ±2π/3 determine the sign of its first sine
coefficient. If the reader retained only the sum within each pair,
the sign disappeared. If the four raw readings remain available,
subtracting the paired readings repairs the loss with no new sensor
access. If every admissible response was symmetrized before the
reader ever saw it, a pure sine and its negative agree on the entire
catalogue. Buying more measurements from that instrument cannot help.

## What the diagnostic decides

For each available matrix A and requested linear coordinate L,
[the algorithm](decision_span.py) tries to write L as a combination
of rows of A. Success returns the exact weights. Otherwise it returns
a direction v satisfying Av = 0 and Lv = 1. Then v and −v are two
physical inputs with opposite answers on the same zero transcript.
This is a worst-case exact criterion for unrestricted coefficients.

| Result | What the reader certified | Cases | New readings |
| --- | --- | ---: | ---: |
| Ready | The retained summary answers the question | 16 | 0 |
| Recover | Raw readings suffice and their summary lost the answer | 16 | 0 |
| Measure | A legal addition distinguishes the answers | 32 | 56 |
| Inaccessible | Opposite answers agree on every legal measurement | 16 | No finite number |

The [trial](check_diagnosis.py) used four degrees and four hidden
integer basis changes at each degree, with five access patterns per
presentation. It used rational points of the unit circle for exact
arithmetic. A separate verifier checked every equality in the original
operator coordinates and rejected 80 deliberately corrupted
certificates. The [packet](decisions.holo) keeps 519 failed
nonempty subsets searched before the first working repair, including
all cheaper nonempty subsets. Failure on the raw record covers the
zero-cost case. Some failed subsets have the same price as the
winner. This is exhaustive small-instance search. The counts describe
constructed cases, not an estimate of prevalence.

[FormalGen and Lean](verification.json) checked [three implications](Decision.lean).
A decoder makes the target constant on equal observations. A raw
decoder and a collision in the summary imply an actual discarded
distinction. Equal replies on every available probe force identical
transcripts for all finite adaptive sequences. These statements
do not verify the Python implementation. The returned witnesses are
checked separately.

## What changed elsewhere in the Lab

I used the committed sources and live files on this checkout. The
checks below concern different mechanisms and do not alter the
Compass tests or the other research lanes.

* **Divisor cube, d0004e74.** The [divisor test](../../divisor_tesseract/README.md)
  leaves 384, 16, 2 and 1 compatible assignments as the observer
  moves from adjacency to magnitudes, connected comparisons and
  finally one sign. It illustrates an inaccessible orientation under
  the restricted unsigned operator.
* **Angular measurements, 60f45422.** I compared the [forecasts](../../automorphic_instruments/one_digit/forecast229.json)
  sealed at 1e4443b3 against the [recorded centers](../../automorphic_instruments/one_digit/grade229.json),
  checking input hashes and the .03 threshold. Four readings had
  90 misses among 144 estimates. Eight had zero on the clean and
  both perturbed versions. This recomputes scoring, not the lattice
  sums or the independent error bound. The [return test](../../automorphic_instruments/one_digit/RETURN229.md)
  shows why admitting an optional factor can change which question
  is answerable. The model class must accompany a certificate.
* **Wall 0, 107d0f3b.** The [scalar bridge](../../../c_wall_0_dihedral/wall0_split228_phase_bridge.py)
  reproduced 65/65 before and 0/65 after folding. The follow-up
  at 065c08ee distinguishes full reconstruction from a single sign.
* **Wall 3, 763f4caa.** The [tensor test](../../../c_wall_2_multitape/moonshot_core/wall3_multilevel_tensor_killcheck.py)
  yields ranks 5, 3, 3 for b=2, then 7, 7, 7 for b=3 and
  **9, 9, 8** for b=4. The historic ledger's blanket full-rank
  characterization at width four overstates the third trial.
  Full-rank examples still exist. The tests do not rule out every
  sparse algorithm.
* **Wall 4, e9a3077c.** A read-only run of the [original benchmark](../../../c_wall_4_weak_eth/kikuchi_torus_vs_z3_benchmark.py)
  here yielded three solves out of four, leaving 72 clauses
  unsatisfied at n=500. Z3 returned SAT once and UNKNOWN three
  times. Its timeout is not evidence of unsatisfiability. The
  unpinned initial vector is a reproducibility issue. The four
  examples cannot establish an asymptotic result.

### What did the three-body update contribute?

The [matched control](replay_walls.py) fixes the exact 500-variable,
2,907-clause instance at seed 9840 and varies only the eigensolver
start. For each start use the same initial soft vector for all
four arms. Keep the original 40 three-body iterations and 2,000
local flips as separate switches. We checked all returned assignments
clause by clause, independent of the solver's unsatisfied counts.

| Components after spectral initialization | Starts 0–11 | New starts 12–23 |
| --- | ---: | ---: |
| Neither | 0/12 | 0/12 |
| Three-body iteration only | 0/12 | 0/12 |
| Local search only | 10/12 | 10/12 |
| Three-body iteration then local search | 10/12 | 10/12 |

The two local-search arms tied in total but traded wins. The
three-body step helped on 11 and 18, hurt on 9 and 19, and both
arms failed on 7 and 16. The [record](walls.json) preserves all
assignment hashes and costs. Initial trials were exploratory.
The extra twelve starts were frozen at 50c8ebbc. All 24 are
repetitions on one problem. This test cannot resolve the effect
on other formulas or whether the exact starting vector accounts
for the original reported sweep.

## Replay and next question

Use `python -B run.py check` with the Lab Python and Lean environment,
setting OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS
to 1 for the numerical replay. The exact cases took 0.97 seconds
elapsed and 0.80 user CPU seconds. The pinned Wall tests took
41.53 seconds elapsed, 39.75 user CPU seconds and 115,492 KiB peak
RSS. Both records replayed byte for byte. The experimenter's initial
unseeded solver run took 44.62 seconds. It is excluded from the
deterministic record.

The useful next test is to hide the observation matrices. The reader
should have to buy evidence that a distinction survived upstream,
prove what it can from a family of compatible instruments, and abstain
when an erased sign and a discarded sign are still indistinguishable.
Keep an explicit price for calibrating that family.

carrier: catalytic_tape
geometry: nested spaces of measurable decisions and pairs with identical replies
tape-native loop: record witnesses of indistinguishability in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
