# Can equations blind to the target still improve a forecast?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Freeze before constructing $202\le r<204$. Calibration on
[200–202](BAND200.md) exposed two different anchor failures and
[unstable inversion](BLEND200.md). On those known packets we tried
whitening the old summaries, then using the reflection equations
directly with seven separate numerical floors. This is the first
transfer of the following choices. There is no claim of an optimal
floor, complete spectrum or guaranteed real-world coverage.

## Inputs and decisions

* Translate the unchanged two searches, collocation grids and
  admissions by two. Expect at least ten admissions and matrix
  coverage of scalar candidates. Score every admission.
* Supply only shuffled integer millionths at 2 through 31, the
  ceiling 204 and the known model. No lower band edge in the
  estimator, comparison waves, state labels or more prime readings.
  Keep the catalytic receipts and all costs of [the anchor](anchor200.py).
  Use .020 in the global search from 8, then the projected ±.01 local
  search for the parameter and weight 37. Retry exactly once with
  .010 globally if any of the eight tangent ranks drops below two,
  $37w^2>38^2$, **or** the local fit hits its edge. Retain both attempts.
  If an alarm persists, abstain and count the packet as failed.
* From that anchor form 96-term [reflection equations](../hidden_41/design.py).
  The first 17 pairs use log heights $\log(2\pi\,41/r)+j/100$ for
  $-10\le j\le6$. The inner 12 use $j/100$ for $0\le j\le11$.
  Fit the four weights at 37, 41, 43, 47 and a single change in $r$.
  To evaluate derivatives take 37 from the anchor and estimate
  the last three by ordinary least squares on the outer equations
  conditional on 37. Hold the heights fixed. Use that same expansion
  point for every reader and center the solves there.
* The nuisance matrix $N$ contains the 11 input derivatives times
  $5\cdot10^{-7}/\sqrt{3}$, the unmeasured responses from 53 through
  89 at unit scale, then a separate diagonal floor of $10^{-11}$
  times one plus the sum of absolute provisional terms over both
  heights. These are scales for a linear error model. Whitening
  uses the SVD of $N$. Keep raw signed estimates and diagnostics.

## Frozen comparison

Let $y=Mx+N\epsilon$ be the centered linearization. Use generalized
least squares on the outer rows to obtain a left inverse $A$.
On the inner rows take seven orthonormal left null vectors $Z$
of the column-normalized design. Measure the residual $z=Zy_i$.
With $U=AN_o$, $B=ZN_i$, $L=UB^+$, compare these four estimates.

1. **Outer** uses $Ay_o$.
2. **Monitor** subtracts $Lz$ from outer. This extra measurement
   cancels all five fitted directions to first order. Report actual
   leakage and check the linear variance identity.
3. **Reverse** adds $Lz$ instead. Report cases where it wins.
4. **Full** uses all 29 pairs directly in the same weighted fit.

The primary geometry prediction is that monitor cuts mean squared
error at 47 by at least 25% against outer and reverse increases it,
on each catalogue grid. Predict full beats monitor there. For full
predict errors at most .0001 in $r$, .01 at 37, .0001 each at
41 and 43, .001 at 47, on every packet on both grids. Report
abstentions separately, include them as failures in universal
claims and compare squared errors only on common predictions.
The fitted derivative, inferred parameters and numerical floor
are model choices. The projection identity alone cannot predict
the realized ordering.

## Independent wave and gas checks

For anchor and full use the same eleven supplied weights in the
[wave reconstruction](forecast198.py), changing only the fitted
parameter. Do not fill in inferred weights in the wave. Freeze
both forecasts and all prime estimates before the independent
shuffled triples. Match by reciprocal unique nearest at .03 in
maximum norm. Commit matches before fourth roots. Integrate both
PARI/GP meshes through term 47 at (208,120,42,352,192) and
(224,136,46,384,256). The second is primary. Expect agreement
within .000001 on the four roots and relative $10^{-7}$ on the
seven [ratios](GAS196.md), and triple differences below .001.
Check finite-wave counts. Predict full matches every state with
fourth error below .001 and maximum relative ratio error below
$10^{-5}$ on both meshes. Compare the eleven-factor product
at the same ratio sites and predict zero full passes for it.
Retain failed checks without reference substitution.

carrier: catalytic_tape
geometry: cancel the fitted directions and use the residual to predict shared errors
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score202.py --check
hardware dependency: none
