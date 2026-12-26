# Can the Compass discover the geometry of its own ignorance?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

[Self-calibration](../self_calibration/README.md) used a supplied
assumption about which readings share a fixed reversal. Remove that
assumption from the learner. Can it infer the groups from a separate,
paid observation that contains no forecast labels? Can it withhold
an answer when even the true grouping would leave a distinction open?

### Worlds

Use every partition of six inputs into unlabelled groups (203), four
times each. Use fresh seeds 1610000 + 100*i for i from 0 through 811.
Keep the prior 6,000 honest training episodes over three opposite
pairs, two frozen forecasts, anonymous sensor and four-step drift.

The menu contains the three training pairs, the previously unseen
agreement pair and two randomly selected disagreement pairs. Leave
two more disagreement pairs out of the entire menu for scoring. The
first four pairs agree and the last two disagree in canonical latent
coordinates. Randomize handle order and endpoint orders. The learner
must classify them from forecast outputs. Give it neither canonical
roles, state identities, group count, membership nor correct answer.

Independently draw one fair fixed orientation per group after training.
Apply a reversal by swapping noisy future vectors between adjacent
opposite endpoints as before. A grouping supports discrimination
when some group contains both an agreement and a disagreement. This
structural label concerns the possible ordinary observations if the
grouping were known, with arbitrary group orientations. It is never
given to the learner.

### Additional measurement

Allow a synchronized calibration pulse. On each tick, every group
independently draws a fair transient bit shared by all its handles.
At each handle observe it through a fixed private binary offset and
the channel orientation. Only the resulting bit is visible. This is
an added simulated coupling. It contains no input from the task sign,
target, forecast or correct decision. The learner knows the pulse
law. Every tick costs six individual observations.

Subtract the first pulse by XOR in each handle's history. Carry the
family of all partitions consistent with within-group agreement of
the normalized histories. For a statistical decision, use the
coarsest compatible partition (equal histories). Record family size,
full map recovery, whether a mixed group exists and whether the
chosen agreement and disagreement really share one group. A finite
match can occur by chance. Do not treat matching pulses as a logical
certificate. A refinement into singleton groups always remains possible.

Primary width 12 ticks (72 readings). Also report 4 and 8. Select
the lexicographically first compatible agreement-disagreement pair in
visible handle order or abstain. Use the previous sequential evidence
test on the agreement first, then on the disagreement. Exchange the
latter decision if the reference appears reversed. A single budget
of 128 readings includes every calibration pulse. Charge abstention
at the amount actually consumed. Stop on insufficient evidence and
count any invalid initial fit as an abstention. Score frozen cuts on
all 16 states up to polarity and their expected forecast loss on the
four untouched starts. Use loss 1 when withholding. Compare controller
agreement separately.

### Paired controls

- Supply the true grouping for free as an upper reference.
- Supply no pulses and assume one group, with the same tie rule.
- At width 12, replace shared pulses with independent pulses for each
  handle. Keep ordinary observations fixed.
- At width 12, uniformly permute the authentic calibration rows relative
  to the handles. This preserves all pulse patterns and multiplicities.
- At width 12, corrupt each calibration bit independently with probability
  .02. Keep the same exact matching rule and report its failures.

### Predictions

- At width 12 recover the entire grouping in at least 97% of worlds.
  Predict whether a structurally useful comparison exists in at least
  98%. Expect at least 95% abstention on structurally ambiguous cases.
- On structurally identifiable cases predict at least 80% correct out
  of all such cases, and at most 1% wrong. Expect higher correct coverage
  than with the one-group assumption. Report mistakes conditional on
  answering as well.
- With independent pulses expect at least 98% abstention overall.
  With permuted rows expect at least five times as many wrong answers
  as in the primary run and at least 5% wrong overall. No threshold
  for bit corruption or shorter widths.
- Enumerate the static unknown-group obstruction. Verify the relation
  between normalized responses, shared reversals and possible answers
  in Lean. Audit deterministic replay using FormalGen. Separate results
  with a supplied common disturbance from what static readings allow.

## Next step

carrier: catalytic_tape
geometry: possible partitions and mixed groups under shared fluctuations
tape-native loop: borrow, disturb, compare, uncompute, restore, verify and select
repro: python3 -B run.py --check
hardware dependency: none
