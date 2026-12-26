# Can the Compass recognize and revise a learned inductive bias?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revision.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Lock before measuring

Start from the [language growth](../language_growth/README.md) apparatus
at `0266a4b2`. Pin its journal to SHA-256
`89cb61427f3f8cf3ac028d6fc135304bc88c5c727f71b60dbb8d7c712c5ebbce`.
Use its 96 physical setups, native charts and old readings. Use new
observations, sensor truths and transfer rules. Train on setups 0..15
and evaluate on 16..95 in each of 16 independently drawn streams.
The same physical templates recur across streams and paired controls.
The unit for reporting consistency of a change is the stream.

## A controlled ambiguity

Split the six-bit chart into four 16-position faces. Observe the first
three. Each has eight ones, drawn uniformly subject to these constraints.
The XOR of the positive positions within each face must be nonzero
and distinct across faces. Require 96 distinct predictions from copying
one face, translating by any four-bit XOR mask and optionally inverting.
The fourth face is withheld. On the structured tasks it is one of
these 96 predictions. The observations, old reading and fit degree
cannot identify which. Verify degree five on all signed completions
relative to the old table.

Generate streams with NumPy seeds 810000000 + stream index, sensor
draws with 820000000 + 1000*stream + setup, and tape comparisons
starting at 900000000 + 10000*setup, with disjoint offsets. For each
position use 256 conditional restarts from the same packet. Decode using
the familiar successor signs. Require at least 144 votes for a sign.
If ambiguous, abstain on the device and omit its update. Count failures.
Use shared random draws for potential outcomes under either sign. Keep
the oracle truth, draws, stream identity, chronology and switch labels
outside the learner. Each buyer receives only its requested evidence.

## Learn, test and revise

Supply 96 signed translation hypotheses and a fallback with no stable
relation. Give each translation initial weight 1 and the fallback 32.
On training devices give all policies one uniformly random extra
measurement per device after the 48. Update by likelihood multipliers
127 for a match, 1 for a miss and 64 for the fallback. This is a
robustness choice. The learner never sees evaluation scores as feedback.

On each subsequent device issue probabilities for **all 16** before
any extra measurement. In the adaptive policy mix the last posterior
with 1/32 of the initial distribution before predicting. Buy the
position closest to 1/2 under this mixture, breaking ties by smallest
index. Update from that position alone. Score the other 15 separately.
The fallback predicts 1/2 before buying and the fraction of remaining
ones implied by balance afterward. All other predictions average the
deterministic expert signs using the current weights. Never threshold
or round weights for the update.

Comparisons use the same 48-position evidence.

- Keep the old readings, use the prior minimum-degree algorithm or use
  1/2 everywhere. These receive no extra comparison.
- Freeze the pretrained distribution. Also report how a single new
  purchase helps on that device without carrying the update forward.
- Keep all past evidence with no forgetting, using the disputed query.
- Use the same refresh as the adaptive policy but probe uniformly.
  Compare the two on the intersection of unpurchased sites as well.
- The adaptive forecast before buying measures what was learned from
  previous sensors. Charge past purchases to it.

## Paired test streams

Pick A uniformly among the 96 rules. Choose B independently from the
two other source faces. Draw change indices independently from 32..39
and 60..67 inclusive. No policy is informed of these choices. All
arms use A on the training sensors and agree through the first change.

1. Stationary keeps A.
2. Switch uses A, then B, then A again.
3. Unstructured switches to independently drawn balanced fourth faces
   at the first change and stays there.
4. Matched counterexample starts at the first change. Starting from
   stationary A, flip four zeros and four ones on the withheld face
   while avoiding the deterministic adaptive buyer's stationary query.
   This deliberately constructed limit uses a known policy. The
   simulator fixes the alternative before asking the policy to act.
   Verify identical adaptive observations and beliefs despite eight
   changed positions. Keep the random probe independent of this choice.

## Scores, hypotheses and verification

Report mean squared probability error (Brier score, lower is better),
forced accuracy, confident correct and wrong decisions, abstentions
and coverage at 90% confidence. Break out positions changed from the
old reading. Include accuracy on flips, missed flips, forecasts on the
same 15 before and after the audit, and the common unbought sites for
active versus random. Price each comparison including pretraining.
Keep predicted degrees, actions and a replayable audit trail.

Measure abandonment as the end of three consecutive posteriors at
or below 20% on the obsolete rule. Acquisition requires three at or
above 80% on the new rule or fallback. Start counting with device one
of each new segment. A segment that ends without success is censored.
Measure higher-confidence failures immediately after a change.

Predict A reaches at least 80% by the end of training in at least
12/16 streams. Predict adaptive pre-purchase Brier error beats frozen
on the B interval in at least 12/16 streams, and adaptation acquires B
and reacquires A in at least 12/16 streams each. Expect at most one
false abandonment on stationary streams. Predict acquisition of the
fallback in at least 12/16 unstructured streams. Make no prediction of
an advantage over random queries. The matched arm must have identical
adaptive histories and identical forecasts to stationary.

Independently reconstruct the filters, calls, scores, degree certificates,
change times and matched alternatives. Check the finite identities with
Lean and replay the measurements under FormalGen. This tests adaptation
within supplied hypotheses, with the refresh and feedback rule supplied.

## Next step

carrier: catalytic_tape
geometry: equally complex continuations and a learned distribution over transfer rules
tape-native loop: borrow, compare, restore, forecast, purchase one comparison and update
repro: python3 -B revision.py --check
hardware dependency: none
