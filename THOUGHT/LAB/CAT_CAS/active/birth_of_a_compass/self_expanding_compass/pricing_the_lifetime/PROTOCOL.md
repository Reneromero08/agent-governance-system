# Can the reader learn when its own training will pay for itself?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures

The [prior result](../revising_the_learning_schedule/REPORT.md)
exchanged fewer early failures for more late ones. Retain its weights.
Use only the first 16 binary development trials already bought in
[experience.holo](../revising_the_learning_schedule/experience.holo).
No held-out outcome, failure or graph can enter the price estimator.

## Budgeted decision

A service lifetime H is a public purchase limit, available before
the first order. The reader chooses a single procedure for this
lifetime. Compare all nine durations and the immediate stay-on-success
policy from the earlier trial. For H through 15,140 compute the sum
of realized development hits up to H. Beyond that, extrapolate each
curve with the sum of its hit counts over the final 8,192 purchases
divided by 8,192. Use integer numerators. Maximize the predicted
total, breaking ties in favor of earlier exploitation then smaller
index. Keep intervals of optimality and near ties in the packet.
Check alternative tail lengths of 2,048 and 4,096 for sensitivity.
They may not replace the declared estimator.

I inspected these development curves before freezing this test.
They favor stay-on-success at 512 purchases, the least costly fit
at 4,096, the inherited duration at 12,288 and 32,768, then a
longer fit at 131,072. The last change is a near tie. These are
development predictions. Each procedure's own sensor purchases,
sequence, reward and trust decision are fixed before transfer.
The learner constructs a cost model from experience in this
experiment. The lifetime input, the model family and the option
to extrapolate are supplied. No neural rewrite is planned.

## Transfer

Use two new disjoint cohorts, each with eight persistent installations
per domain, plus two independent-redraw controls per domain. Use new
seeds at both scales for binary banks and graph routes. Each
installation has one exogenous problem stream of 131,072 purchases.
A policy cannot see future problems or other policies' responses.
All ten procedures are independent of the horizon once chosen.
Record the ten trajectories once and charge each horizon its exact
prefix, including incomplete training. A choice before any purchase
permits this reuse. Verify that a new observation cannot change any
previous order. Retain the pinned procedures, training addresses,
competing scores, actual transcripts and rollback path. Freeze
before revealing scores. Test the batched implementation against
the previous scalar policy and verify physical feedback from the
original coordinates. Repeat the cold runs and check restoration.

The five budgets are 512, 4,096, 12,288, 32,768 and 131,072. Primary
units are the 32 persistent installations. Score each installation
by its equally weighted mean hit fraction at these five budgets.
Report paired 10,000-resample 95% intervals over installations.
Compare the learned choice against every fixed policy including the
best fixed choice selected in hindsight. For this last comparison,
reselect that best fixed choice in each bootstrap draw. Require
a two-point gain over the inherited duration with positive gains
in both cohorts and a positive lower bound. Require a positive
lower bound against the best single fixed choice for a stronger
claim about the value of conditioning on the lifetime.

Report the observed best policy by budget, regret versus that
budget-specific reference, and the actual advantage of the long
fit over the inherited one at 131,072 separately. The latter
prediction fails if the longer fit does not win in aggregate.
Evaluate independent redraws and interpolation separately. Do not
count correlated prefixes as independent replications. This test
cannot establish adaptation to an unknown end time or an ability
to shorten training mid-session.

carrier: catalytic_tape
geometry: reward curves for competing learning procedures over a finite budget
tape-native loop: store competing schedules and forecasts in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
