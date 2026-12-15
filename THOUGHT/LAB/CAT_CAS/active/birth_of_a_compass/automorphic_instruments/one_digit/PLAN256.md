# Study 256. Does arithmetic predict how to measure 61?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh thin256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

## Prediction before rendering

Predict the weights at $6+5i$ and its conjugate, ordered against
the larger member of the norm-five pair. Same 76 numerical Picard
levels (first 43 then 33), radius 68, order 64, unknown gain,
absolute log cap $9.5\cdot10^{-6}2^{-b}$ before centering. Require
both errors at most .03 including the full reference intervals.
No new spectral bands or earlier 61 references. The information
known before this test includes the [53 repair](STUDY255.md) and
the separate, granted-contrast [peak model](PEAKS255.md).

**Primary.** On the short grid use the 88-line instrument (thin)
and the three-action switch from 53. I predict 76 guarantees over
every allowed pilot and final error, with at least one reuse or
one-bit purchase. A refusal or unresolved case cannot pass.
Test the additional prediction that the switch identifies exactly
those levels where the original clean estimate misses .03.

**Why prune.** For an ideal multiplicative Gaussian lift the
ramified and inert primes are fixed by conjugation up to units.
At these angular orders each contributes a common real Euler
factor to both conjugate sums. Their product factors out of the
difference, even after division by its leading term. In the formal
log, pure powers remain and mixed terms disappear. Remove every
ratio whose reduced numerator contains 2 or a prime 3 modulo 4
unless the ratio is an integer prime power. This removes 66 lines
through 64, including 60.84 and 61.2. It does not assume that the
formal log series converges at the measurement point or that the
solved waves are exact Hecke data. Check formal cancellation and
numerical residuals after grading.

## Fixed alternatives

Each packet contains 1,535 sites $t_j=jh$. Use both the short
spacing $\pi/\log 61$ and the longer $\sqrt{2}\pi/\log 61$.
Compare the 88 retained lines with the unpruned 154 on both
grids. Kaiser parameter 6 and relative cutoff $10^{-10}$ in
each case. A synthetic survey before registration showed that
the original full sum row costs about 1,046,452 in absolute
coefficient sum on the short grid and about 12,668 on the longer
grid. The corresponding predictions for the reduced row are
5,678 and 4,861. All four forecasts are separate experiments.

Run the following four policies on each of those instruments.
All start with a noisy real-part-four pilot. Quote the least
depth 0 through 11 giving a coupled output radius no larger
than .03 for raw, .026 for margin. Quote zero reuses the pilot.
A positive depth buys a fresh packet. A missing quote refuses.

* Switch uses the raw quote if 0 or 1. If 2 or 3 buy depth 5 at
  real part five instead. Otherwise refuse.
* Raw and margin buy their quotes at real part four.
* Gap buys depth 5 at real part five if the estimated anchor gap
  is below 1/3, and uses margin otherwise. A nonpositive squared
  gap always refuses. The cutoff is a heuristic based on 53.

Charge each arm separately, including pilots on refusals.
Count 1,535 extra bits per added depth. The switch sends one of
four decisions including refusal (two fixed-width bits). The
remaining policies need at most four bits per decision. Quote
generation sees the declared instrument and a single perturbed
packet, without an ID, clean tape, sign class or reference.
Shuffle the order. Price a random pilot and four sign challenges
per level and instrument. Archive prices before fresh samples
and predictions before running either even-sector grader. Bind
each by SHA-256. Test restoration and invariance to gain.
Report sign reversals and cyclic reassignment as negative controls.

## Independent check

Use both mixed products at $(16,7)$ and $(17,4)$ and the pure
mode $(6,5)$ in the even-sector inversion. Require the sum
identity, intersections and agreement on the earlier anchor.
Use 192-bit Arb on two interleaved groups. A numerical failure
will be reported and repaired separately. Grade the complete
continuous error cube on the stored wave. A failing lower bound
requires an actual reachable perturbation. Enclose all pilot
prices. If an interval straddles an action boundary, check every
compatible action before declaring a pass. Preserve open cases,
including any counterfactual packet absent from the paid trials.
Any follow-up repair will keep the original results intact.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh thin256.py --check
hardware dependency: none
