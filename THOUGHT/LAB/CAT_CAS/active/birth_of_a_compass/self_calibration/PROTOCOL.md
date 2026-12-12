# Can the Compass check its own feedback?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

[When to stop](../when_to_stop/README.md) answered incorrectly on
every systematically reversed world. Test whether revisiting known
starts can diagnose and correct a reversal before answering. Also
test the previously uninformative offer. It supplies an agreement
prediction for a pair as novel as the disputed pair.

Use 512 fresh seeds 1510000 + 100*i for i from 0 to 511. Retain the
prior simulator, six training starts, 6,000 honest training episodes,
four-step drift, repeat-invariant binary sensor, two frozen parity
forecasts, two unlabeled offers and six held-out starts. No additional
training outcomes. Reuse the prior learned coordinate and query
selector. The controller stays private to evaluation.

## Three experimental roles

- F is a familiar opposite pair drawn from training starts. Supply
  anonymized previews of the three such pairs in random order and
  choose the first with agreeing and opposite-end sign predictions.
- D is the other, unchosen offer. The forecasts must agree on its
  output signs. It was withheld from training.
- Q is the chosen offer. The two forecasts predict opposite signs
  on it. The calibration procedures must not see the correct answer,
  physical state, orientation flags, evaluator's maps or other sensors.

The pairing of endpoints and membership in the initial training set
are given. Novel means unseen during initial training, even when
measured repeatedly. If a required prediction is absent or invalid,
abstain at zero and count the case. Freeze selection before outcomes.

Each read returns one noisy future vector. Alternate endpoints
within a role. Use an independent balanced panel per role. Apply all
eight combinations of reversal after training to the same panels.
Mask bits 1, 2 and 4 reverse F, D and Q respectively. Reverse by
exchanging the two full vectors of every adjacent pair as before.
Include independent uniform shuffles of all three panels and a
shuffle of Q alone. Shuffle each 128-vector panel once and keep
prefixes fixed. The simulator may compute counterfactual panels.
No decision may read an unused suffix.

## Rules and cost

Use the previous sequential test separately within each stage.
A vote matches the first forecast when its predicted sign agrees
with the new observation. On F and D, both forecasts agree and the
test estimates whether the channel is reversed relative to training.
On Q the test estimates the apparent winning forecast. Return a
decision at evidence ratio 200, decline if both ratios fall to .01
or less and cap the entire procedure at **128 individual observations**
including all calibration visits. Stop on any stage refusal. Give
priority to a threshold reached at the last observation.

1. Unchecked uses Q only. It repeats the previous stopping policy.
2. Familiar uses F then Q. Exchange the Q decision if F looks reversed.
3. New reference uses D then Q. Exchange the decision if D looks reversed.
4. Diagnose uses F then D then Q. Record the estimated orientation
   on familiar and new starts separately. Apply the D correction.
   This assumes a common orientation on both novel pairs.
5. Guard uses F then D. Decline if the orientations differ. Otherwise
   continue to Q and apply the common correction.

## Predictions and verification

Report every rule and channel. Primary endpoints are correct, wrong
and withheld answers out of 512, plus mean total observations.
Score the recovered partition across all 16 starts up to global
reversal. Report costs by role, controller agreement, conditional
errors and expected forecast loss on the six held-out starts.
Charge loss 1 for abstention. Report calibration errors separately.

- Expect at least 98% correct with Familiar on honest (0) and global
  (7) channels and at least 95% wrong under new-only reversal (6).
- Expect at least 98% correct with New reference on 0, 7 and 6,
  with mean total cost below 64 on each. Expect at least 95% wrong
  when Q alone reverses (4).
- Expect Diagnose to identify both F and D orientations in at least
  98% of trials for each of 0, 7 and 6. Predict Guard withholds at
  least 98% on 6. Predict at least 95% wrong even with Guard on 4.
- Expect New reference to withhold at least 98% on the all-shuffled
  condition. Report Q-only shuffling without a threshold.
- Enumerate the binary orientation and answer possibilities. Check
  whether adding both references breaks the earlier two-world
  ambiguity when only the disputed pair may lie. Verify the decision
  algebra in Lean and audit replay with FormalGen.

This is a calibration of a designed family under changes after an
honest training period. No procedure receives a trusted answer at
query time. Reversible tape accounting covers the sensors.

## Next step

carrier: catalytic_tape
geometry: familiar and novel agreements as references for a disputed cut
tape-native loop: borrow, disturb, read, uncompute, restore, verify and calibrate
repro: python3 -B run.py --check
hardware dependency: none
