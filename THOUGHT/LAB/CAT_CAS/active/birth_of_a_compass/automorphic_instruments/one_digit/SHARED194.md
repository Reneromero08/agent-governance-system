# What if all 17 equations carry the same errors?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B shared194.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a follow-up to [the unseen test](TRANSFER194.md). The
first search correctly identified 30 candidates. Three moving
forecasts missed the tighter .003 target on weight 47. No weight
missed .01. The fourth-zero reference is still being integrated.
This panel is now known. Keep those predictions intact.

## A change in the error model

At the fitted parameter, keep the 17 original pairs of heights.
Write the residual as $Ax-y$, with one column per unknown
coefficient at 41, 43 and 47. For the same heights, add the
derivative $d$ of this residual with respect to the spectral
parameter using the original raw estimates as provisional
weights. Allow the common parameter to move by a single unknown
amount. The derivative holds the sites fixed. A common scale
factor depending on the parameter has a derivative proportional
to the residual itself and vanishes at an exact solution.

Model the right-hand-side errors by $Bz$, with the following
columns in $B$.

* For all twelve measured primes, use the derivative of the
  residual with respect to that input multiplied by half its
  cell width, $5\times10^{-7}$. Include terms 82, 86 and 94 in
  the derivative with respect to the weight at 2.
* For each remaining prime from 53 through 89, multiply the
  response by the classical bound $(p+1)/\sqrt p$. A single
  coefficient displaces all 17 equations together.
* Keep the earlier [diagonal numerical floor](../hidden_41/design.py)
  of $10^{-8}$ times one plus the sum of absolute known terms
  at both heights. This is a modeling scale.

Use generalized least squares with design $[A,d]$ and weight
$(BB^T)^{-1}$. Use a singular value decomposition of $B$ for
the whitening step. Keep raw predictions even if an estimate
is impossible. No new prime readings, spectral search, site
optimization or wave samples. Controls use ordinary least
squares on the original three columns, add only $d$, include
only the 53 column as a fourth unknown, keep $d$ but use just
the diagonal of $BB^T$, or whiten $A$ while fixing the
spectral parameter.

## Test and limitations

Freeze forecasts before the score. For the full model predict
lower mean square error at 47 than each control, improved
median absolute error at 47 over the original fit, fewer than
three .003 misses and all three weights within .01 on all
30 states. Report paired errors, spectral changes, ranks and
condition numbers. Compare the full model's error with the
individual linear bound from a Euclidean unit ball in $z$.
Also give the box bound for this estimator. A failure of a
putative bound remains in the record.

The signals come from the same nonlinear fit and its rounded
inputs. A Euclidean ball, independent boxes and an actual
population are distinct hypotheses. No claim of probability,
coverage of the nonlinear error or generalization follows
from fitting this panel.

carrier: catalytic_tape
geometry: shared input errors in 17 modular reflection equations
tape-native loop: borrow, restore, project common errors, predict three weights, check both grids
repro: python3 -B shared194.py score --check
hardware dependency: none
