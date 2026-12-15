# How much does an unknown log gain cost?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gain263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Archive protocol](PLAN263.md) / [Prior model](FANPROOF262.md) /
[Known-gain costs](SITES262.md)

## What changes

On the same analytic stress test, remove knowledge of gain.
Keep the known baseline shape $F_0$ with a double zero at
$.75+10i$, 139 outer signed directions and bounds
$F_v=F_0+E Uv$, $|v_p|\le1$, and the former 10,240 sites.
$E=9.5\cdot10^{-6}/2^{27}$. A real log reading is

$$
g+\log|F_v|+\eta_j,\qquad |\eta_j|\le E
$$

for one unrestricted real constant $g$ within each world.
No extra readings to calibrate it. No uncertainty in the
baseline model. This is a mathematical challenge inside
the same finite product family. It uses no new eigenlevels.

## Decisions before any new optimization

The five earlier signed price vectors have nonzero sums.
They cannot be reused directly under this gain model. Try
a charitable control on their original 384 times by
refitting prices. Compare to one new design on the same full
grid, independently of any observed values. Use eight
midpoint projections and both value projections for each.
Compute support using a free constant variable in every
linear program. Require exact gain cancellation at
the integer price level and charge any coefficient residual.
For the full design, attempt a matching minimax cost proof
with interval inverse, strict inactive margins and signed
prices. Allow active coordinate bounds. Derive the
indispensable time indices, treating a tight box constraint
as free. Test necessity even on a single adaptive zero path.

For all candidates include the log remainder, the common
integer tick error and complex angular interpolation. Retain
the same two contours (.048 and .2) on the nominal column.
Score radius by intersection of strips. Select a nominal
schedule by minimum distinct site count among subsets of
these eight directions with both amplitude directions, then
minimum number of directions, then lowest mask, at the
original .000062025793 diameter. If none qualifies, retain
the tightest available bound and state the miss.

Predict the original 384 times cannot preserve that diameter
even if the reader changes. Test with an actual pair from
the real-objective solution. Give both waves exactly the
old integer readings, allowing their gains to differ. For
the full grid predict ten nonsingular linear certificates,
a nominal diameter below .000065, and a match within 5 percent
of the directly measured lower bound. Test both witnesses
with the rounded primal scaled by .99998 and direct interval
checks on all their own sites. Missing a diameter by an upper
bound alone is inconclusive. Preserve all adverse outcomes.

## Wider question

Find an analytic guarantee for arbitrary transcripts, including
nonzero shifts, in the same family. Treat any such estimate
as a separate result from the nominal price. Charge its extra
prior, sides of the complex plane, ambiguity and sensor costs.
No comparison to a measured answer can change the above
protocol.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh gain263.py --check
hardware dependency: none
