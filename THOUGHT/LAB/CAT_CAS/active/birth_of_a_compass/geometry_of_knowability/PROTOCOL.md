# Geometry of Knowability protocol

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

Freeze before running the new observers. The two randomized protocols,
the six deterministic profiles and the proposed tetrahedron were already
examined. They are mathematical calibration cases. The behavioral tests
below are new. This is an internal protocol, without external sealing.

## Family and scoring

Use the original four hidden ports, uniform signed translations, a fixed
all-positive receiver input and the first two hidden ports as query.
A plan draws one public signed permutation independently of the frame
and reveals its identity. The receiver reports its implementation in
the receiver coordinates. One purchase per plan. All consistent frames
carry equal weight. Confidence is the larger of the two vote fractions.
First pool labeled outcomes, then compute the formula from mean absolute
bias E, its population standard deviation floored at 1/384, sigma=0.27,
and the participation dimension of the six conditional pair means.
Retain the latter matrix to distinguish it from the one-question curve.

Check the previous pair exactly by enumerating all 384 hidden maps.
A random conjugate of (1,3,4,2) competes with an equal mixture of random
conjugates of (1,2,4,3) and (2,3,4,-1), in signed one-line notation.
Check attainable profiles for every deterministic probe. Derive the
convex hull and test whether the maximum certainty difference at equal
raw moments can be attained with equal participation dimension.

## Independent observers and transfer

- Shuffle the 384 public buttons once with seed 31600. Allocate four
  disjoint blocks of 96 to A training, B training, shared calibration,
  and test. Equivalent actions under coordinate changes may recur.
- Each observer gets independently recoded public and receiver ports
  and a separately permuted button vocabulary using seeds 31601 and
  31602. The query follows the recoding. Only matched calibrations have
  a shared identity. Never send original button IDs to a policy.
- Use all 16 sign preparations. Read every port through UVu at four dirty
  phases, invert and verify. Reuse the deterministic calibration panels
  when simulating training trials. Each trial supplies an opaque receiver
  panel and the measured Boolean answer. The learner estimates vote
  proportions by grouping indistinguishable panels. Supply no posterior
  labels, vertex list, symmetry features or rank. The full training sweep
  covers every hidden frame in independent random order per button.
  Also freeze prefix models at 24 and 96 frames per training button.
- Researchers supply two different summaries of repeated public
  interactions for lags 1 through 8. A uses aggregate state and question
  autocorrelations. B uses the distribution of Hamming distances and
  question changes across preparations. Group training histograms by
  summary, backing off to the global histogram for an unknown summary.
  Include a question-blind control for A. Construct the observed support
  and hull from the full training histograms before seeing the test set.
- For zero-local-label transfer present 96 paired calibration buttons.
  A predicts their histograms from its own training, B groups those
  predictions by B's summaries. Repeat in reverse. Also shuffle the
  pairing with seed 31604. Do not tune on held-out feedback.
- Draw 512 test menus with seed 31603. Each contains two disjoint sets
  of three held-out buttons with random positive integer weights 1..9
  normalized within a plan. Choose before seeing the receiver outcome.
  Evaluate at 2/3, 3/4 and unanimity, equality included. Compare uniform,
  fixed signal, fixed certainty, full R, adaptive, independent,
  transferred, shuffled, blind and prefix policies. Ties split evenly.
  Report exact expected coverage, regret versus the best possible plan
  per requirement, full-profile matches and choice agreement. Also
  score the strict preference reversals between requirements separately.
  All test scores integrate out the hidden frames. The menus reuse
  buttons. Do not treat them as independent new worlds.

## Exploratory follow-up

Added after seeing results c9ff443a13bf006a8ae7498bf54d27ce71a79672c2527c8826c310fc6ac34847
from the design above. The original prediction digest starts 11d915942347.
The two local models were missing summaries on 7 and 5 held-out buttons.
To distinguish replacing a student from adding to its knowledge, use the
student's existing prediction on every familiar summary. On an unfamiliar
one use the imported prediction if available. Otherwise keep the original
global fallback. Compare the same operation with shuffled lessons. Keep all
menus, thresholds, examples, original policies and seeds fixed. This uses
the same test set and cannot serve as fresh confirmation.

## Next step

carrier: catalytic_tape
geometry: confidence distributions from publicly randomized signed probes
tape-native loop: borrow, disturb, sense, invert, verify and compare responses
repro: python3 -B run.py --check
hardware dependency: none
