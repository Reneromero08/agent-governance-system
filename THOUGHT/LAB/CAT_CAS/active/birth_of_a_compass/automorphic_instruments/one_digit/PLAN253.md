# Study 253. Does a noisy pilot predict the precision needed for norm 37?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh emit253.py --pilots | bash ../compass_cpu.sh predict253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

## Prospective contract

Use the next split prime after 29, namely 37 with Gaussian direction
6+i. The mixed direction is 11+8i at norm 185. No new levels or bands.
The 76 old centers, their previous results, the estimator and the
earlier calibration targets are familiar. The ordered targets at norm
37 are withheld. Commit this design and prediction code before
simulating the pilots. Commit decisions and final sample predictions
before starting an independent even calculation. Retain all failures.

The source is Study 251's 1,535-site log magnitude tape in channel 64
at parameter 4, t=0,.5,...,767. Its archived fixed-point ticks have
scale 10^12. The simulator adds bounded log errors before re-centering.
A bit halves the allowed error on all readings of a level, starting
at 9.5 ppm. Charge 1,535 pilot readings. For a positive depth b charge
a fresh 1,535 readings, with 1,535 b added precision bits. At depth
zero the pilot itself supplies the final point. Tally each separate
stress campaign only as a control, never as free data.

## Decisions before answers

* The primary pilot uses fixed pseudorandom signs at full amplitude.
  Stress pilots use either sign of the Q stencil, or either sign of
  the mixed line G. Each is a separate experiment. A decision receives
  one centered noisy packet alone. It cannot pool trials or call the
  simulator. Use fresh independent deterministic signs for final
  measurements, without selecting signs to improve estimates.
* Keep Study 252's two-line estimator and the same rational stencils.
  Learn h,d,l again on synthetic integer weights only. With H the
  line at 37/5, G the line at 37, set R=H/h, T=(G-l*S*R)/d,
  X=sqrt(2Q-S^2). Predict (T+RX)/2 and (T-RX)/2, oriented by
  the larger norm-5 weight. Keep the tick rounding convention.
* Primary policy. Apply Study 252's unchanged .018 noise budget to
  the perturbed pilot as center. Pick the first passing b in 0..11.
  This leaves a .012 empirical reserve for projection bias. Hypothesis:
  on the primary pilot all 76 choices suffice for .03 against every
  admissible final error at their chosen depth. A single concrete miss
  refutes that claim. Test exact minimality separately. Score a choice
  of zero against the entire original cube as well as the actual point.
* Controls. Repeat without the bias reserve (.030). A conservative
  option transports .018 across every center compatible with the
  pilot before requesting precision. Compare zero, one and the best
  common fixed depth. Use a separate attack aligned with the two
  full gradients to test insufficient depth. A nonpositive estimated
  gap or unavailable depth is an abstention, never a pass.
* Test whether the .012 assumption survives, and whether the known
  norm-5 vulnerability explains every failure. The gap sign alone
  could miss the stronger norm-37 mixed line. The reserve is an
  assumption until tested against the even reference.

## Custody and controls

Emit pilots to the predictor on standard input. The predictor applies
the same pure decision function to one row at a time and audits local
data-file opens. Hash each centered packet. A halving of the error cap
is the resource model, without independence between pilot and final
measurement errors. The sealed five-pilot panel gives conditional
tests. A statement for every possible pilot requires a separate bound.
The point controls compare the signed ordered pair, the same prediction
reversed, and a one-level cyclic shift. Report a clean reference check
using the nominal tape only after the precision commitments.

## Independent grading

Use even cosine inversion with interval residuals for the anchor,
anchor square, 6+i and 11+8i. Report the full 76, with 43 and 33
separated. A robust pass requires all admissible final errors within
.03 on both weights against the whole reference intervals. A miss
requires a concrete input outside .03 even at the nearest reference
edge. Otherwise mark open. Validate signs with reversed-pair and
cyclic-level controls. Report realized pilot/final errors, abstentions,
underbuying, overbuying, and bound the minimum by a sufficient depth
and an explicit failure at a cheaper depth. If needed, tighten the
reference separately without altering any decisions. Retain initial
boxes, grade and reason for each refinement.

The calculation is conditional on the numerical Picard model, fixed
reader and finite tapes. There is no claim about arbitrary primes,
independent spectral populations or astronomical observations.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh emit253.py --pilots | bash ../compass_cpu.sh predict253.py --check
hardware dependency: none
