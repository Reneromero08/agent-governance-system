# Does the location rule transfer to a hidden coefficient at 37?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states

Freeze before fitting the new coordinate or scanning for new states.
The [earlier experiment](../spectral_170_178/README.md) used ten inputs
to estimate the weight at 31. Placing a pair at 37 then failed to
estimate **31**. Here 31 is measured and **37** is the target.

## Registered coefficient test

Use exactly the first eleven prime weights through 31 to six decimal
places. Give the arithmetic estimator no state identifiers, band,
catalogue radius, coefficient at 37 or above, wave samples or zeros.
The [profile fit](../spectral_170_178/complete170.py) stays the same.
In the truncated series through 512, x at 37 multiplies the known
terms 37 m for m = 1 through 13. There is no 37 squared term.
Jointly infer x and r with the original nine inversion sites spaced
by .02. Scan r from 8 to 180 in steps of .25, refine local minima,
clip x to [-2,2] and record the interleaved defect. Keep every fit.

Freeze that r for every comparison. Keep 0, +/- .02, +/- .04 and
+/- .06. For the last two sites use +/- u. Fit x again by the same
least squares for the even part, with the same clip. Compute all
six placements, in every case estimating the coefficient **at 37**.

| Name | u |
|---|---|
| fixed | .08 |
| p31 | log(2 pi 31 / fitted r) |
| inward | log(2 pi 37 / fitted r) - .02 |
| p37 (primary) | log(2 pi 37 / fitted r) |
| outward | log(2 pi 37 / fitted r) + .02 |
| p41 | log(2 pi 41 / fitted r) |

The primary prediction is at least 95% within .01 inclusive in **each**
band at p37 and smaller mean absolute error than fixed, p31 and p41
in each. Report signs, clipping, mean, median, maximum and every miss.
The offsets test whether the precise turning point is necessary or
whether a nearby placement works better. No claim of exact optimality.
Do not select among these arms to score the primary prediction.

## Node test and ordering

Compare the fixed and p37 fits and a zero-fill control (x=0), all
at the same fitted r. Include a measured-37 control at this same
r only after unblinding. Use width 8, the previous +/-192 and +/-48
contours and 1/32 root spacing. Match within each band by strict
reciprocal closest triples of the first three positive zeros, excluding
the origin, at nine decimals, maximum coordinate difference <= .03.
Ties abstain. The fourth is withheld for a separate direct Mellin
test at <= .03. Predict that every state at p37 gets both the right
identity and fourth zero. Score the hidden weight separately. Report
the intersection of all three tests. Do not exclude hard cases.

Freeze arithmetic estimates before opening wave comparisons. Freeze
triples and matches before grading fourth predictions or comparing
to longer prefixes. Replay from stripped inputs and independently
check the coefficient calculation by direct Bessel summation at
the same fitted radius. Check results by decimal scoring.

## Two separate populations

1. All 469 published odd states in the earlier 140 to 150, 150 to 160,
   160 to 170 and 170 to 178 panels (112, 122, 126, 109). These were
   already studied and higher weights were available in prior work.
   The rule and target are fixed in advance of this transfer test.
   Use the previously frozen wave triples and direct Mellin references.
2. A separate new numerical test in 178 <= r < 180, above the last
   odd entry in the [catalogue](https://zenodo.org/records/15490636)
   and inside the existing search interval. Search for odd modular
   states by minimizing the residual of sine/Bessel collocation on
   a uniform mesh at spacing <= .005, refining every local minimum
   with padding on both sides of the band. Merge duplicate refinements
   within 1e-7. Accept candidates only by modal consistency, before
   Compass fitting. Require two different collocation grids with
   relative residuals <= 1e-6, refined r difference <= 1e-6, agreement
   within 1e-5 on coefficients 1 to 45, and Hecke multiplicativity
   error <= 1e-5 through n=45. Normalize a1=1. Record rejected minima.
   The comparison needs at least ten accepted states. Report any
   insufficiency or inconsistency. No claim of exhaustive or certified
   spectrum. Keep this test separate from catalogue counts.

For the new panel round only the arithmetic input to six decimals.
Check estimates against the separately reconstructed second solution.
Make a separately shuffled wave panel using the previous collocation
reader from the rounded r alone. Use two direct PARI/GP Mellin meshes
on the second solution for the four comparison zeros. Keep the previous
1e-6 mesh and .001 first-three wave gates. Report any failures. This
panel shares modularity across generation, inversion and validation.
It is a test on new numerical states inside the model, with no measured
black-hole data or general theorem.

carrier: catalytic_tape
geometry: paired heights at a predicted Bessel turning point
tape-native loop: borrow, restore, fit on eleven weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
