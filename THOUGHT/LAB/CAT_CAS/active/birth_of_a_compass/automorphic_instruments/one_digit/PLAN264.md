# How many time samples must a finite midpoint reader buy?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Starting bracket](STUDY263.md) / [Analytic assumptions](DUAL263.md)

## Freeze

The previous goal turn made progress. It pinned the worst compatible
midpoint diameter on one schedule to within 1.4 percent, certified
308 sites sufficient and left a large gap in the number needed.
This study concerns that unresolved gap. Keep the same finite
radius-68 order-64 family with 139 adjustable outer coordinates,
a known double-zero baseline at $.75+10i$, one free constant log
gain per wave, fixed 10,240 candidate times and site error
$E=9.5\,10^{-6}2^{-27}$. Use the same integer convention, rounding
inside the budget, Euclidean distances and **diameter at most
.000062025793** in the .2 disk for every compatible observation.
The .03 weight tolerance stays fixed. No new bands or archive levels.
The analytic challenge is a control inside the current finite model.
It does not replace the 76 numerical Picard levels.

## Smaller common schedule

The largest already published dual entries in Study 263 concentrate
near the start. This is plausible because all 139 frequencies map
to a short arc just below pi per sample and the desired functionals
vary smoothly with frequency. Test whether signed combinations of
a few nearby samples approximate all five functionals sufficiently
well when the residual in the original bounded coordinates is paid.
Regard all historical grades as seen. The design can use the known
family and past designs. No simulated data, true coefficients,
gain, answer key or realized prior tape enters site selection.

Keep the original direction set (indices 1,4,7,8,9) in the first
comparison. Use a training pool consisting of the initial 128
times (0 through 127). Design bounded-coordinate dual rows with
exact zero mass, allowing a nonzero coefficient mismatch. Refit
while removing times from the common support. Test chronological
prefixes of sizes 8, 16, 32, 64, 96, 128, a common-support path
using the least heavily used time across normalized objectives,
and a nonadaptive truncation by the earlier reported price masses.
Keep all attempts and refusals. Recompute every candidate with
integer prices and interval arithmetic using the old two-strip
amplitude bound, complex polygon and order-six residue formula.
Prices need only be valid. Numerical optimality is unnecessary.
Choose the smallest passing support, breaking ties by exact
certified upper and then lexicographically by time. Include
the 308-site incumbent. Predict a passing support below 128
times and a reduction by refitting versus unmodified prefix
sampling. Retain rejected schedules. Register any later repairs
before testing them.

## Necessity and delivery

A smaller support can still leave ample freedom. Seek **actual**
opposite waves separated beyond the target for rejected sets.
Use a common baseline integer transcript throughout and verify
both signs at every site claimed compatible. Prove a lower bound
on the number of necessary queries for *any* deterministic adaptive
choice among all 10,240 times, using a family of sets that every
zero-path schedule has to hit. Here zero path means the path on
the same rounded baseline observations after recentering. A small
price gap, a tangent example or the loss of a sufficient test
does not count. Seek a bound of at least five. Freeze the
construction separately before testing it.

Seal the common schedule and interval bounds before evaluating
any new observations. Test the actual sparse point reader on
two new constructed waves using independent fixed seeds 264019
and 264041 in the same sign and amplitude family as PICK263,
with gains -1/4 and 3/4, plus a translated copy of the first
at gain 1/4. Cover all signs of the complex plane. Distinguish
point error from diameter. Keep every failure. Register the
reader before generating those controls and seal outputs
before direct grading. Check borrowing and restoration, charge
the time list, weights, input observations and reply. Document
offline work separately.

Use current FormalGen and Lean for the transferable algebra.
Keep the analytic and interval arguments independently replayable.
No physical or infinite continuation claim follows.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay264.py --check
hardware dependency: none
