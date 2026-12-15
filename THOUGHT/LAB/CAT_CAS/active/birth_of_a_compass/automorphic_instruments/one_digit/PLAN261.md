# Can the Compass locate every zero it counts?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Starting point](STUDY260.md) and [error calculus](CONTOUR260.md)

## Frozen inputs and predictions

Use the same 76 anonymous magnitude packets as Study 260. No new
bands, times, angular channels, labels or measurements. Keep .03
per weight. The task here is spatial resolution of zeros of the
finite normalized sum on the same rectangle. Use the widened
1.01 raw multiplier and total product error $4\,10^{-15}$ of
Study 260. Those allowances came from the earlier archive audit.

This is a new localization test on reused data. A previous run
already reported 417 zeros counted with multiplicity, one disk per
wave and six illustrated locations on packet 55. The earlier
Newton search also reported 407 unverified proposals. These totals
and some centers are known to the designer. The reader may not
load any former centers, counts, labels or grade. Report overlap
with all previously published locations during grading only.

Use only public geometry, the anonymous dyadic fits, projection
residuals, public transfer prices and the derivative box. Recompute
the outer count from those fits with the existing polygon rule.
Use the real-part retry on abstentions. Compute localization
without opening a reference table. Seal all decisions before
regenerating the numerical reference.

## Two experiments on each packet

1. Rerun the original 60-start grid as control. For each candidate
   use the old uniform bound with radius .01 and also allow a local
   radius search. Test containment and pairwise disjointness.
2. Start afresh on the boundary. Use logarithmic derivative power
   sums of the estimated polynomial, Newton identities, polynomial
   roots and local Newton polishing. Treat all quadrature and
   floating steps as proposals only. Double quadrature on an
   unresolved packet, up to 256 Gauss nodes per side, starting
   with eight per side. Never initialize from the grid. If still
   incomplete, record that result before a deterministic fallback
   using independent centers of a subdivided rectangle. No projected
   center is an answer until certified.

Round proposed centers to a millionth. Try the dyadic radius
ladder 1, 2, 4, ..., 32768 in millionths and include the
intermediate target radii 1000, 3000, 10000 and 30000. Demand
closed disks contained in the rectangle, strictly disjoint from
all earlier accepted disks on that packet. Use Taylor dominance
including the estimated center error, series tail and an
uncertainty bound over the entire disk. Compare three bounds
at identical centers. Use the uniform price, the earlier least
frequency damping, and a tighter price combining the joint budget
with per-frequency caps. Fill the slowest decaying frequencies
first. Charge numerical product defects explicitly. Require a
strict positive integer reserve on every release.

Stop a method when the trusted total count is accounted for.
If short, report the residual count, attempt to certify a compact
multi-zero disk by higher-term dominance where candidates overlap,
and distinguish this from an unlocated remainder. Never call a
failure to separate information-theoretic. Grade every release
against a separate interval calculation of argument increments.
Check reverse orientation, smaller margins, arbitrary shifts of
packet keys, duplicate candidates and a control with a known
double zero. Include all computation and acquisition costs.

**Forecasts before search.** The moment method without fallback
will account for at least 400 zeros and at least 70 complete
packets. Including the fallback, predict all 417 in disjoint
single-zero disks of radius at most .03, at least 330 of those
at radius at most .003, no false release and no input beyond
the Study 260 tape. Predict fewer proposal evaluations for
moments than for the earlier grid, counting each sampled value
and derivative together as one evaluation. Preserve failed
predictions. A repair after seeing refusals receives its own
record. No reuse of the grading data in a blind decision.

## Mathematical extension

Seek a pair of admissible products sharing a bounded-error
magnitude transcript but with incompatible root locations or
multiplicities inside the rectangle. In particular test whether
a double root in the model creates a square-root precision cost.
Prove both membership and indistinguishability before making
a necessity claim. This is separate from matching the frozen
76 numerical tables. No existence or infinite continuation claim.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay261.py --check
hardware dependency: none
