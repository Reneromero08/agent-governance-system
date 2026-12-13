# Can disagreements at 61 predict the missing weight at 67?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

We have already seen the [two-weight errors](t204_geometry.json).
On 14 of the 30 primary outputs the predicted minimum-variance
pair differs from (6,8). The fixed pair is more accurate on all
14. These are secondary tests on known states. The additional
collocation grids used 78 and 80 terms but retained no values at
67. Freeze these rules before recomputing any responses or
extracting that coefficient. Keep all primary results unchanged.

## Diagnosis

On each selected pair split the nominal variance at 61 into the
11 rounded inputs, the response to 67 squared, the remaining
five prime contributions, and the diagonal numerical floor.
Expect the floor to account for more than half of total nominal
variance across the 14 fixed fits. At the same fitted operators,
zero the floor contribution only in the score. Predict this
reverses the preference at 61 on at least ten of the 14.
Report the full crossover as a function of a common floor multiplier.

Test the signed prediction of error, response times reference
weight at 67. Expect subtraction to remove at least 90% of
the summed squared error at 61 on those 14, for both rules
on both grids. This oracle calculation is diagnostic only.

## Forecast before extracting the new target

Use fixed pairs A = (6,8) and B = (10,11) at the original sites
in [the protocol](TRANSFER204.md). With $x$ the fitted value at
61 and $s$ its signed response to unit weight at 67, predict

$$
\widehat c_{67}=(x_B-x_A)/(s_B-s_A).
$$

A zero denominator is a failure. Subtract the predicted leakage
from A at 59 and 61 as a further diagnostic. Also promote 67 to
a ninth unknown and solve once using the union of 34 reflection
pairs with the original noise model and the 67 column removed
from it. No access to the catalogue, graded errors, references
or comparison waves in the predictor. Keep both runner-up
packets in a separate supplement. Reproduce the frozen fixed
and adaptive estimates as an input control.

Predict that both estimates get at least 24 of 30 primary
outputs within .10 at 67. Predict the nine-parameter estimate
beats the difference on mean squared error. Report .001 as
a stricter diagnostic, and all errors at 59 and 61. Require
agreement to $10^{-6}$ between the two new values at 67 and
exact replay of the earlier grid checks on all 32 states. Show
all failures. This is a test of extrapolation to another prime
on the same states. Transfer to another band remains open.

carrier: catalytic_tape
geometry: contrast two different sensitivities to a missing coefficient at 67
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score67.py --check
hardware dependency: none
