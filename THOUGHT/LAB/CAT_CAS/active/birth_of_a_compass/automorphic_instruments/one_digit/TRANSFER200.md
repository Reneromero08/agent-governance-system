# Can the Compass place its own observations on a fresh band?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Freeze before generating any candidates in $200\le r<202$.
Transfer the [known-panel rule](SITES198.md) with the settings named
in [the previous report](BAND198.md). Test two new uses of the same
local responses. First, combine settings whose errors partly cancel.
Second, use disagreement to infer a further prime weight.

## Observation and separation

1. Translate [the two searches](catalogue194.py) by six from 194–196.
   Keep their union and all disagreement diagnostics. Predict at
   least ten admissions and no scalar-only state. No completeness
   claim. Supply just eleven shuffled integer millionths through
   prime 31. No spectral seed, identity, other prime value, comparison
   wave, sensor reply or lower limit specific to the band enters a fit.
2. Run the ordinary global [moving search](MOVING.md) from 8 through
   202 with nine reflection sites at spacing .020 in log height.
   From its winner allow ±.01 local shifts with the full ±232
   integration window. Fit $r$ and $w=c_{37}$ jointly by eliminating
   the weight at each trial as [before](search198.py). Keep the
   unbounded estimate. The .020 fit is the common anchor.
3. Use the [frozen derivatives and scales](sites198.py) at the anchor
   for all eight spacings .005 through .040 in increments of .005.
   Keep the two signed rows $v_h$ of the scaled least-squares response
   for each spacing $h$. Each row has eleven input directions scaled
   by $5\cdot10^{-7}/\sqrt3$ and three unit columns for 41, 43 and 47.
   Freeze the decisions before fitting other spacings. No adaptive
   restart, exclusion, change of cutoff or access to grading data.
4. Compute the eight local fits for comparison from the same global
   estimate. Charge each method the distinct fits it would need,
   including the anchor where used. Share a fit if two tasks pick the
   same spacing. Report the global sweep, response construction and
   number of local kernel products separately, including work of the
   full diagnostic sweep. Keep all short lists and edge hits.

## Five readers

| Reader | Parameter and 37 choices |
|---|---|
| Anchor | One joint .020 fit |
| Fixed | .015 for $r$ and .025 for $w$ |
| Adaptive, primary | Minimize $\|v_h\|$ separately for each target as on the previous panel |
| Pair | Minimize the squared norm of a convex combination over all pairs for each target |
| Independent | Same pair as above, choose the blend as if errors at different spacings were independent |

For Pair, include singletons. Write $u,v$ for two rows for the
same task, $A=u\cdot u$, $B=v\cdot v$, $C=u\cdot v$. For an
interior solution put weight $t=(A-C)/(A+B-2C)$ on the second
estimate. Test interior solutions only when $C<\min(A,B)$.
Use exact rational arithmetic on the stored binary64 entries for
selection. Break ties by fewer fits then increasing spacing tuple.
For Independent use $t=A/(A+B)$ on that pair, retaining a singleton
unchanged. This control ignores the cross term only in blending.
Blend $r$ and $w$ separately. Keep both components of every local fit.

Predict Adaptive beats Anchor in median absolute error on both
tasks and beats Fixed on $r$. Predict a tie or worse against Fixed
on $w$. Predict different adaptive settings for at least half the
packets. Predict Pair improves both adaptive medians and beats
Independent in mean squared error for both targets. Report ties,
paired wins and misses separately. Risk comparisons in the local
model do not imply sample-by-sample accuracy.

## Can an error reveal an additional prime?

In a first-order local model the error of $w_h$ includes a contribution
$k_h c_{41}$ where $k_h$ is entry 12 of the weight response (one-based).
Use the difference between .040 and .025 to predict

$$\widehat c_{41}=(w_{.040}-w_{.025})/(k_{.040}-k_{.025}).$$

Also use the differences .035 minus .025 and .040 minus .025 as a
two-by-two system with columns 41 and 43. Predict both coefficients
by solving that system. Report zero denominators or determinants as
abstentions counted against the full denominator. No clipping. These
are additional computations, never inputs to selection or wave
reconstruction. Predict at least 90% of single estimates within .05
at 41, and at least half of paired estimates within .10 on both
weights. Compare the two methods at 41 and report signs separately.
After scoring, substitute actual rounding errors and weights 41, 43,
47 to check how well the linearized responses explain the errors.
That diagnostic is allowed to use answers and cannot affect predictions.

## Reference and scoring

* Reconstruct each wave with its own $r$ and only the eleven measured
  weights, as in the [previous trial](TRANSFER198.md). Save seven
  normalized gas ratios, a direct eleven-factor control and only the
  first three root estimates. Commit all forecasts and additional
  prime predictions **before** building comparison waves.
* Pair by reciprocal unique nearest triples at .03 in maximum norm.
  Commit matches **before** isolating fourths. Replay the integer
  sine counts. Score all admissions against the second grid and
  the second PARI/GP quadrature through 47. Check the first grid
  and first quadrature too. Require ordered roots, mesh differences
  at most .000001 for zeros and $10^{-7}$ relative for ratios, and
  comparison triples within .001 of direct values. Report every
  failure. Run the previous [256-bit check](mesh198.py) at maxima
  of zero and ratio disagreement, worst Adaptive fourth and gas
  errors, and every failed mesh check. It cannot replace a score.
* End to end means correct identity, fourth within .001 and **all
  seven** relative gas errors below $10^{-5}$. Record $|r-r_*|\le
  .0001$ and $|w-w_*|\le.01$ separately. Predict all five readers
  reach all three targets on every candidate. Predict the direct
  product fails the gas test for every state. Predict Adaptive and
  Anchor differ by less than 2% in median worst gas error.
* The [model](https://arxiv.org/html/2502.02661v2) supplies the
  symmetry and prime labels. Results concern a finite candidate
  panel, with no claim about a physical black hole.

carrier: catalytic_tape
geometry: transfer a task-dependent choice of reflection sites and use shared errors to predict another prime
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score200.py --check
hardware dependency: none
