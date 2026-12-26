# Can a prediction teach the Compass which positions are neighbors?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks

Freeze this test before scoring. The [parent](../active_cadence/README.md)
at `92d2cc63` supplied a ring. Here a switch exposes 22 named
controls with no timing, coordinate, direction or parity tag. The same
private permutation is used for a whole calibration panel. The learner
must carry every order consistent with an identified lag graph.
This experiment adds paid examples of the prediction outcome.

## Prediction

Under the uniform fixed-count prior, readings alone are invariant to
every permutation. Even a ticket and probes at one distinct control
cannot reveal the order. A ticket and **two** distinct controls
should identify adjacency in its lag graph through a third moment.
Reversing the sensor polarity should preserve the sign. An undirected
lag-three graph and the promise of regular cyclic motion should
determine every other undirected lag graph. Lag two alone should leave
multiple possible lag-one graphs. Prove the distinction and enumerate
the ambiguity. No arrow of time is predicted.

## Paid evidence

Use four settings in order, given as (high count K, low tickets, high
tickets) out of 67. They are (8,2,30), (6,2,30), (8,30,2), (8,6,24).
Keep the prediction channel fixed. Run eight independent charts per
setting. Seed NumPy default_rng streams by [792331, setting 0..3,
chart 0..7, stream]. Draw the chart with stream 0 and the two
independent halves with streams 1 and 2. Use batches of 1,024 rows.
Sample a fresh uniform K-subset for every row by sequential sampling
without replacement. Generate eight independent noisy binary readings
per control and eight conditionally independent ticket outcomes per
task, all on that row's word. Pass only counts through the restored
tape. Do not supply K, the sensor, the word, the permutation, the
true score, any actual lag-one outcomes or the chart seed to the
graph estimator.

A ticket uses the parent's fresh random start conditional on (0,1)
and a later first symbol 0. Let C count high-to-high steps for the
selected successor permutation. The repeat probability is

    (22 + 28K + 196C) / (67(22 + 14K)).

Use steps of three and two on the **same** ring and the **same**
sensor panel. Separately, use a successor that cycles within consecutive
segments of sizes 5, 7 and 10 in private order. This is a control for
assuming a single clock. Also shift the step-three ticket column by
one row within each batch and fit from the readings alone.

## Frozen estimator and scoring

Use per-half sizes 1,024, 4,096, 16,384, 65,536 and 131,072 as nested
prefixes. The last size is primary. For each pair of distinct
controls compute the sample covariance of the ticket count with the
product of the two sensor counts. For the readings-only control use
the mean product. Remove additive endpoint effects by multiplying
each value by 20 and subtracting both endpoint row sums over distinct
pairs. Use exact common integer scales. Split the 231 pairs at the
unique largest spacing, taking the higher group. With ties abstain.
Require identical upper sets in the two independent halves to release
a graph. No degree, edge count, connectivity or true shape is supplied
to the split. Count exact, incorrect and abstaining releases, also on
the mismatched and readings-only controls. Report the full costs.

Only after extraction, for the clock tasks give the decoder the
step length and the hypothesis of one 22-cycle. Transfer from **step
three alone** to all other offsets 1 through 11 and check every pair.
Give no credit for abstention. Compare with interpreting that graph
as step one. From step two count candidate one-step graphs, their
intersection and the effect of one anchor. Reject the irregular
control as a regular clock if the components prevent it. Record
predictions before reading chart answers for scoring.

## Does the original policy transfer?

After graph scoring give the controller K, the sensor and ticket
return. On the lag-one task evaluate all 2,048 alternating-position
histories with two further freely chosen controls. Use the same
family of fixed-weight clocks as each setting, uniform conditional
draws, one unit cost and gross returns 10, 11 or 12. No waiting
penalty. Use position order on a recovered cycle with arbitrary
origin and direction. Separate the exact conditional test on correct
graphs from finite-panel graph recovery. Recover the original score
at the original parameters.

Compare no extra observations, the unchanged original two-probe
policy including its purchase bits, its schedule with an optimal new
decoder, the best newly planned pair after the eleven observations
and the best feedback policy. Recheck whether the earlier twenty
profiles determine optimal scores, how often every optimal first
probe is a revisit and when it has zero standalone incremental value.
Retain failures. This tests access to a calibrated family. Inferring
every decision parameter from unlabeled observations remains open.

## Next step

carrier: catalytic_tape
geometry: anonymous lag graphs and the family of compatible cyclic orders
tape-native loop: borrow, shift by pi, extract paid counts, reverse and verify
repro: python3 -B run_order.py check
hardware dependency: none
