# When does the Compass need another sample?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Register before searching 184 <= r < 186. The [miss at 182–184](../hidden_47/README.md)
and its repair motivate this test. A sign scanner can skip two roots
in one cell. A fitted local extremum can miss them too.

## Prediction from the geometry

Suppose a real wave has second derivative bounded in magnitude by M
on a cell of length h. Let A and B be nonnegative lower bounds on
the absolute values at its ends, with known signs. For nonzero
endpoints, predict the following sufficient test for an exact count.

    sqrt(A) + sqrt(B) > h sqrt(M/2)

Then equal signs imply no root and opposite signs imply exactly
one. With a known zero at the origin and B > M h²/2 the first
cell contains no other root. Never treat equality as success.
We will prove the criterion, test failure at the boundary and
audit the actual inequalities with rational arithmetic. It concerns
the **finite sine sum** defined below. The numerical construction
of the sum and its agreement with the physical model have separate
checks.

## Frozen population and inputs

* Translate the two-grid discovery in [the previous trial](../hidden_47/PROTOCOL.md)
  by +2. Keep the padding, 1/400 grid, local refinement, duplicate rule
  and thresholds. Retain every minimum and reason for rejection.
  Require at least ten numerical candidates.
* Use only grid one's first twelve labeled prime coefficients through
  37, rounded to six decimals. Keep the same radius fit, increasing
  the ceiling from 184 to 188 and refining both endpoint cells. Flag
  either defect above 1e-6, keep every fit. Reuse the frozen three-column
  estimator for 41, 43, 47. Grade raw weights, clip only for constructing
  the wave. No label, true radius, band-specific lower bound, measured
  wave, higher weight or reference zero enters a forecast.
* For the new arithmetic wave, form Hecke coefficients through n=47
  from those fifteen inputs including three predictions. Compute the
  scaled radial profile using the previous bounded contour with angle
  1.50 and 1216 nodes on u=j(3.75/1024), j=0,...,1024. Set the first
  entry to zero, normalize by maximum absolute value, apply trapezoid
  endpoint weights and round to the nearest multiple of 2^-52. The
  resulting coefficients b_j define the entire test function
  F(t) = sum b_j sin(u_j t). A common positive quadrature factor is
  immaterial. Freeze the packet itself for independent verification.

## Scans and controls

Cover (0,12], including the first cell adjacent to the central zero.
Use a deliberately coarse initial grid of spacing 1/2. Record the
number of sign changes seen at the coarse grid. Track cells whose
root count changes after refinement. Use the following scans.

1. Primary. Start with M2 = sum |b_j| u_j², M4 = sum |b_j| u_j⁴.
   Bound endpoint curvatures with central differences and the M4
   Taylor remainder, using zero curvature at zero and M2 at the
   far boundary. On each cell take the smaller of M2 and the larger
   endpoint curvature bound plus M4 h²/8. Bisect inconclusive cells.
   Use every new midpoint to bound curvature there by the same
   central-difference rule. No extra derivative samples.
2. Run the same scan with M2 everywhere. Count scalar samples for
   both methods excluding the known origin, separating sign checks
   from root refinement. Include all cells, even beyond the fourth.
3. Compare a fixed 1/32 mesh, the [parabolic probe](../hidden_47/probe.py)
   and the coarse sign scan on the same sine sum. Also transfer the
   old width-8 arithmetic transform with and without its probe at 1/32.

Use rigorous sign enclosures and rational cell tests in both bounded
scans. A cell unresolved after 18 bisections or an unknown noncentral
sample sign is a failure to certify, never an inferred count. Isolate
the first three roots to width at most 1e-11. Freeze the triples before
matching. Seal the matches before refining the fourth. Score at nine
decimal places. Include all abstentions. No change to the primary
test after looking at answers.

## Grading

Use the previous shuffled, rescaled third-grid comparison wave from
the rounded first radius, and strict reciprocal unique nearest triples
within .03 in max norm. Densify its scan to 1/128. Check against
separate direct Mellin zeros in PARI/GP 2.17.3 using the previous two
quadratures with sign meshes 1/128 and 1/192. Keep the 1e-6 mesh
agreement and .001 wave gates. Recompute both original collocation
solutions for the 47 check with the previous 1e-10 first-45 replay
and 1e-5 intergrid thresholds. Any failed gate invalidates the result.
Score hidden weights using grid two. Report fit flags and scores for
every arm regardless of outcome.

* Predict all finite-wave scans close on both curvature rules with
  the same counts. Predict that at least one coarse sign count
  undercounts. Predict the local rule uses fewer samples in total
  than the global one and averages under 384 screening samples.
* Predict >=95% of rows recover all three hidden weights within .01.
  Predict the primary matches all states and passes every fourth
  at .03, with >=95% passing the tighter .001 fourth check.
* Report whether either earlier probe would have made a difference.
  A panel with no missed pairs for that scanner cannot establish its
  ability to repair one. Include the old missed state as a separate
  development example, outside every new-panel score.

carrier: catalytic_tape
geometry: bounded curvature and hidden crossings
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score_guard.py --check
hardware dependency: none
