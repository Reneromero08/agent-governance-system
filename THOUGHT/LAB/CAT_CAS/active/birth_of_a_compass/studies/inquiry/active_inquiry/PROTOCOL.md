# Can the predictor choose the observation it needs?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

The [last study](../prediction_control/README.md) supplied a useful
opposite pair to the learner. This time the learner gets a choice.
The old eight-even-start split made every unseen pair useful. Reserve
one even pair so that a fresh pair can be uninformative.

Use 256 new seeds 1310000 + 100*i for i from 0 through 255. Reuse the
previous linear coordinates, independent drift, binary borrowed sensor,
permuted signed targets and four-step forecast loss. Of the four even
latent parity pairs, choose three uniformly for 6,000 stratified noisy
training episodes. Pair means antipodal physical states. The menu
contains the remaining even pair and a uniformly chosen odd pair in
random order with independently randomized endpoint order. Hold the
other three odd pairs out of all learning and previews. The evaluator
keeps parity, state identity, future labels and the slow sign private.

## Decision rule and controls

Retain all invariant parity forecasts tied for minimum empirical loss,
using exact scores and the previous local tie break for deployment.
Only two unlabeled sensor bytes per candidate are visible at decision
time, one per endpoint. Choose the pair with the greatest disagreement
between fitted future vectors. Decline if all agree. Apply the same
rule separately to each singleton menu so the decision cannot depend
on a promise that one choice is useful. Freeze all decisions before
generating any query outcomes. An abstention retains the original fit.

Compare to uniform random choice (exact mean over both possible
purchases per world), the other handle, greatest minimum Hamming
distance to observed stable codes, and a label-free rule that prefers
the greatest increase in affine rank of the stable codes over GF(2).
Use the first menu item to break tied positive scores or ties in the
baselines. The same sensor previews are available to all rules.

Evaluate the two purchases counterfactually. Never pool outcomes
across purchases. Use nested budgets 2, 4, 8, 16, 32 and 128 additional
noisy episodes in total, half at each endpoint. Refit the empirical
forecaster at each budget. For a negative control shuffle the same
purchased future vectors across their inputs at each budget. Repeat
the uncertainty check after fitting. Count both unique wrong answers
and ties. Compare forced deployment using local coefficient order.

## Endpoints

Primary budget 32. Measure agreement with the slow sign on all 16
states up to a global bit reversal, and exact expected normalized
forecast loss on the six unseen test starts. Lower is better and
forecasting zero gives loss 1. Compare the frozen control
policy as a secondary endpoint. Fit it independently on 6,000 episodes
from all eight even starts as in the earlier study, without access to
the inquiry. No policy data or test views enter the predictor.

Predictions for this designed family, before running:

- At least 250 of 256 useful pairs selected. At least 250 correct
  acceptances and 250 correct refusals on singleton menus.
- At least 245 full recoveries at budget 32. Beat uniform random by
  at least .15 in recovery and .05 in mean test loss. Compare within
  seed, showing both gains and losses. No superiority over the
  label-free affine-rank rule is predicted.
- At most 165 recoveries with shuffled outcomes at budget 32.
  At budget two expect at least one unique but incorrect forecast
  partition after the useful purchase.
- Report all budgets and controls whatever the outcome. Check all
  possible initial pair subsets and menus in canonical coordinates.
  Verify the algebra of the decision and its limits in Lean, replay
  the sampled results and audit the linked FormalGen evidence.

This tests selection within an available menu and a specified
hypothesis class. The physical matching of endpoints is supplied.
The learner has no latent parity feature. Independent stochastic
episodes run in software. Reversible tape accounting covers sensor
acquisition.

## Next step

carrier: catalytic_tape
geometry: disagreement among tied forecasts on new starts
tape-native loop: borrow, disturb, read, uncompute, restore, verify and choose
repro: python3 -B run.py --check
hardware dependency: none
