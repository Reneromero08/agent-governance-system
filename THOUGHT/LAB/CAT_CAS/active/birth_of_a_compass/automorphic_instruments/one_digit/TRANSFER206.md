# Can disagreement tell us when a prime estimate is accurate?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Register before generating $206\le r<208$. The prior
[experiment](SENSITIVITY204.md) motivates an intervention on the
linearization point and a test of shared error. This is a finite
calibration in [Hartnoll and Yang's model](https://arxiv.org/html/2502.02661v2).

## Calibration already seen

On the 30 primary outputs of 204–206, we tried four noise floors,
then varied extra sites and the number of nuisance columns treated
as fitted coefficients. Repeating the 34-pair fit around the
30-pair values for 37 and the spectral parameter brought the
maximum error at 67 down from about .194 to .0021 or less.
One extra site at offset 18 alone made it worse. With that site,
canceling the predicted effect of 71 or fitting 71 directly got
all 30 within .001 at 67. We tried floor multipliers 0, .001,
.003, .01 and .1 in the forecast of uncertainty. These choices
are exploratory. We did not inspect any values of 71.

## Order and information

1. Translate the [earlier searches and admissions](TRANSFER204.md)
   by two. Expect at least ten states and matrix coverage of all
   scalar admissions. Keep every admission and discrepancy.
2. Use shuffled labeled integer millionths on the first eleven
   primes through 31 and the ceiling 208. Keep the anchor width
   238, search from 8 and preserve the rank, Hecke and edge alarms.
   Keep [distinct candidates](RESCUE204.md) in both sweeps before
   testing any. Try the .020 winner first. If it fails, try the
   .010 list in order up to eight, stopping at the first passing
   candidate or abstaining. Count every sweep and local trial.
   No true parameter, band floor, additional prime, wave comparison
   or grading data in the estimator.
3. Commit all numerical predictions, interval decisions and wave
   triples before computing comparison grids or triples. Commit
   matches before isolating fourth roots and running the direct
   quadratures. Keep unsuccessful and missing packets in all
   admission denominators. Compare squared errors on common outputs.
   No tuning or replacing a failed test on this band.

## Fixed readings

Use the original [six-parameter 30-pair fit](fixed202.py).
Keep the two fixed fits at offsets (6,8) and (10,11), the
34-pair difference and nine-parameter joint estimate of 67
from [the previous protocol](DIAGNOSE204.md). Call these the
first pass. For 59 and 61 also compare the two fixed pairs
using the smaller maximum predicted variance at the original
scale and again with just the numerical floor standard deviation
multiplied by .003 in scoring. Keep the solver unchanged. Prefer
(6,8) on equality. Predict the reduced score lowers the mean
squared maximum error when the choices differ. If they never
differ, report no evidence of advantage.

Recompute the 34 pairs once using the 30-pair values of $r$ and
37 as the new anchor. Rebuild all earlier terms, heights and
derivatives with the same rules. The extra height is the pair
at $\log(2\pi\,53/r)+.18$. Use the recentered system throughout.

* A is the joint fit of nine parameters including 67 on the
  recentered 34 pairs.
* B fits the same parameters on 35 pairs, adding the extra site.
* C fits ten parameters on the 35 pairs, promoting 71 from noise.
* For each of A and B compute its 67 estimate $y_i$ and signed
  response $s_i$ to a unit weight at 71. Predict the 71 weight
  by $(y_A-y_B)/(s_A-s_B)$ and correct A at 67 by subtracting
  $s_A$ times that prediction. Equal gains fail this test.

## Trust before grading

Model $y_i=u+h_i\cdot z$ with $u$ the weight at 67 and the
**same** $z$ in the unit box $[-1,1]^{51}$ on both readings.
Use the actual fitted rows on the noise matrix. Multiply the
first eleven rounding columns by $\sqrt 3$, the five unseen prime
columns (71 through 89) by 2, and the 35 floor columns by .003.
Pad the absent height of A with zero. Use the unit floor for
solving in every case. The assumed coefficient ranges, linear
approximation and numerical floors are model assumptions.

Put $d=y_A-y_B$ and $g=h_A-h_B$. For each $\lambda$ in
$\{0,1\}\cup\{h_{Aj}/g_j:g_j\ne0\}$, the error of A lies in

$$
\lambda d\ \pm\ \sum_j |h_{Aj}-\lambda g_j|.
$$

Intersect these intervals using exact rationals on the saved
binary64 values. Compare with independent boxes for A and B,
equivalent to using only 0 and 1. Record inconsistency as a
failure. Forecast **pass** if the whole error interval lies in
$[-.001,.001]$, **miss** if disjoint, and **open** otherwise.
Use the midpoint to correct A at 67. Check floor multipliers
0 and 1 as diagnostics. Neither may replace the .003 result.
Check whether the common model can also realize each endpoint.

## Predictions and failure conditions

* First-pass difference at 67 passes .10 on at least 80% and
  beats the original joint fit in MSE. Recentering lowers the
  joint MSE at least 100-fold. B is worse than A by MSE.
* The corrected A, midpoint and C all pass .001 at 67 on every
  admission. The two estimates of 71 each pass .10 on at least
  80%. Report .001 too. No cherry-picking across references.
* The shared interval contains the actual signed error on every
  admission. Its median width is below half the independent
  median. It decides at least half of all admissions and strictly
  more than independent boxes. No false decisions. Require at
  least one correctly predicted miss. Report exact indices.
* For every admission the 30-pair fit passes the earlier six
  thresholds and fixed (6,8) passes .001 for both 59 and 61.
  Using only the original eleven weights at the 30-pair estimate
  of $r$, predict every reciprocal unique triple match within
  .03, fourth zero within .001 on both meshes, and all seven
  [gas ratios](GAS196.md) below relative error $10^{-5}$.
  Expect no complete seven-ratio passes for eleven Euler factors.

## Reference checks

Use [the two lower grids](CHECK67.md) and sine projections at
.492 for 67 and .464 for 71 using the same projection settings
through term 47. Keep previous rank, residual and through-47
checks. Require pairwise agreement at 53, 59, 61, 67 and 71
within $10^{-6}$ for all applicable estimates. Score both grids
and both projected values. A discrepancy blocks an accuracy
claim. Use the same wave and gas quadratures as 204–206 with
identical thresholds. Preserve the finite-wave count audit.
Numerical agreement cannot certify catalogue completeness.

carrier: catalytic_tape
geometry: limits on a shared hidden coefficient from two correlated readings
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score206.py --check
hardware dependency: none
