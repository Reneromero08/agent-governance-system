# Can the disagreement among four readings predict the next two prime weights?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_four208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## What has already been seen

This is a second experiment on the 33 states of
[208–210](TRANSFER208.md). I have seen the grid results through 97,
including the accuracy of the two-reading inversion and the
failure of the early fit at 61. The current wave integration is in
progress. Neither the weights at 101, 103 and 107 nor any new
readings beyond the eleventh extra pair on this band have been
examined. The targets are new. The states are reused.

On the previous 206–208 band I inspected sensitivities on packets
0, 2 and 4 for ten through thirteen extra pairs. On packets 0 and
4 I extended the designs through 21 and compared subsets of
three and four readings on an approximate error budget. I used
only the fitted operator, sensitivities and estimated noise. The
early four looked very ill conditioned. The four with 13 through
16 extra pairs had much lower estimated error at 103. Later
nonconsecutive choices could reduce this further on those two
packets. I fix the consecutive comparison here.

## Predictions from the original eleven weights

Keep the same shuffled integer millionths and 30-pair anchor.
Use the same 96-term kernel, fourteen fitted parameters and
numerical floor as [the two-reading forecast](predict208.py).
Extend the ten and eleven extra pairs with offsets 47, 49,
51, 53, 55, 57 in this order, in the same units. Let $x_i$ be
the resulting reading of 89 after $35+i$ pairs. The early
comparison uses $i=10,11,12,13$. The primary uses $13,14,15,16$.
They overlap and have different costs.

For each reading compute the response to modes 97 through 113.
Form one row $M_i$ from 1 and the three responses at 97, 101
and 103. Subtract the contributions of the eleven composite
modes using the Hecke relations in equations 10 and 11 of
[Hartnoll and Yang](https://arxiv.org/html/2502.02661v2).
Use the supplied weights and the original six-parameter
predictions of 37 and 53 wherever needed. Solve the four
equations by exact rational elimination on the saved numbers.
Seal both sets of predictions before testing a fifth reading or
opening any new coefficient references. Also report results of
omitting the corrections on the primary design.

Align the eleven rounding coordinates, the numerical errors at
each reflection pair scaled by .003, the eleven composite
uncertainties and the remaining three prime weights at 107,
109, 113 with assumed magnitude at most two. For composite
intervals allow half a millionth for supplied inputs and the
registered .01 and .001 for inferred 37 and 53 respectively.
Keep these as separate box coordinates shared across readings.
Use zero padding through pair 52. Given the error matrix $E$,
the radii are the absolute row sums of $B=M^{-1}E$.
Report whether all coordinates are inside. The floor, the
linearization, the three prime bounds and the omission above
113 are hypotheses. Conditioning is part of the test.

Predict for the primary design, counting all admissions

* Every 89 and 97 within .001 and every 101 within .03.
* Every 103 within .10 and at least half within .03.
* Lower mean squared error at both 101 and 103 than the early
  design and than omitting the composite corrections, on each
  reference.
* Smaller predicted radii at 101 and 103 than the early design
  on all states. Predict full raw interval coverage on the two
  new targets. Also apply the prior resolution rule to each.

## The unused reading

Form the seventeenth reading only after sealing both solutions.
With the same subtraction use $M_{17}\hat\theta$ as its forecast.
The shared radius is the absolute row sum of $E_{17}-M_{17}B$.
Compare to adding all radii separately. Predict every corrected
reading fits the shared radius and at least 90% have a smaller
radius than half the separate bound. Predict lower mean squared
error than setting the fitted 103 contribution to zero and
than reversing its sign. The rows are nested. This tests a
withheld response inside one mathematical model.

As a secondary measurement divide the fifth discrepancy by
the net signed sensitivity to 107 after the four fitted effects.
Report .03, .10 and sign accuracy, and the radius after removing
the 107 coordinate and dividing the remaining support by the
absolute gain. No minimum accuracy is claimed for 107. Zero
gain is an abstention. Seal those forecasts too.

## Independent grades

For 101, 103 and 107 use two distinct 47-term sine projections
at heights (.326,.320,.308) and (.331,.324,.312) respectively.
Use the first catalogue parameters and coefficients with 320
samples, shift .43, angle 1.528, density 288, and the second
with 336, .61, 1.534, 272. Add a simultaneous collocation solve
at heights (.306,.356), 148 terms, 312 samples, shift .29,
angle 1.534, density 256 at the second parameter. Require full
rank after fixing the first coefficient, residual at most
$10^{-6}$ and through-47 disagreement at most $10^{-5}$.
Require the range across the three for each target at most
$10^{-6}$. These references share the underlying catalogue.
Use the existing three references for 89 and 97.

Require each error threshold on every reference. Mark the
interval comparison unresolved when the reference spread is
greater than half its radius. Preserve all results in case of
reference trouble. No replacement, removal or retuning.
Score missing or singular outputs as failures. Report common
counts for mean squared error comparisons. Changing an earlier
estimate cannot repair a failed target in the original study.

carrier: catalytic_tape
geometry: four common coefficients and a fifth consistency check
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B check_four208.py --check
hardware dependency: none
