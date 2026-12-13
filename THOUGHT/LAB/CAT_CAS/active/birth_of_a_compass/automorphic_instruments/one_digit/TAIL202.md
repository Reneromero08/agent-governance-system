# Can the error at 47 predict the next prime weight?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check53.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a prospective **new coefficient on known states**. Keep
[202–204](TRANSFER202.md) unchanged. Its predictions and both
grids through 47 are known. The [error decomposition](t202_sources.json)
suggests a different limit after correcting input rounding.
No coefficient above 47 is in the saved catalogue. The earlier
collocation solver used higher columns internally. Treat the new
test as a withheld observable, with shared states and symmetries.

At each frozen full fit, write $A$ for the 29-row weighted left
inverse and $h$ for the column of 53. Let $s=(Ah)_{47}$.
In a design-only check $s$ ranged from $1.31$ to $1.77$ times
$10^{-6}$, while the norm of the remaining tail response was
below $8\times10^{-14}$. Treating 53 as a free target on the same
rows gives nominal uncertainty above 4.5 on every packet. The
nominal floor already overestimated observed errors. This is a
reason to try a second placement, not a guarantee of failure.

Freeze the estimates before computing new references. Keep the
eleven inputs, anchor, expansion point, 96 terms and whitening
scales fixed. Retain every signed estimate.

* Fit all six unknowns on the original 29 pairs by moving the
  53 column from nuisance into the design. Repeat with 17 **extra**
  pairs at $\log(2\pi\,47/r)+j/100$ for $-10\le j\le6$. Both
  calculations use the same anchor and initial outer 17 estimates.
  Predict that the extended fit reaches .001 at 53 on every
  packet and reduces MSE at 53 by at least a factor of ten versus
  the six-parameter fit on 29 pairs. Predict it also lowers the
  47 MSE by at least a factor of ten versus the original full fit.
* Test whether the discrepancy between the original and extended
  estimates of 47 divided by $s$ predicts 53 to .10 everywhere.
  Also give the assisted result replacing the extended estimate
  by the catalogue value of 47. Predict the same .10 threshold
  and a reduction of at least 95% in the original MSE at 47 after
  subtracting $s$ times the new reference at 53. The latter two
  checks use answers and cannot count as blind recovery.
* After committing forecasts, fit at the two saved spectral
  parameters separately using new modular collocation grids.
  Use heights (.575, .625) and (.59, .66), 80 and 78 modes, 180
  and 196 samples per height, fractional shifts .37 and .61,
  contour angles 1.532 and 1.537, trapezoid densities 224 and
  248 per unit through 7. Normalize coefficient 1, scale all
  remaining columns to unit norm and use least squares with
  rcond $10^{-13}$. Require full rank, relative residual at
  most $10^{-6}$, reproduction through 47 within $10^{-5}$,
  agreement of both 53 estimates to $10^{-6}$. Report all
  failures, grade both grids separately and never drop a case.

carrier: catalytic_tape
geometry: sensitivity of one missing coefficient to the next prime at two placements
tape-native loop: borrow, restore, freeze forecasts, compare two new collocation grids
repro: python3 -B check53.py score --check
hardware dependency: none
