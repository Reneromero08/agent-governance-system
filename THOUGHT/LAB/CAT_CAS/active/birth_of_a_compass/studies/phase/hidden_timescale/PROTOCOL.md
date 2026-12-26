# Can the Compass discover the time separation at which a signal returns?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B timescale.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Register before measurement

[Fresh outcomes](../fresh_outcomes/README.md) told the learner to look
one reading back. Here the first useful separation d is hidden. Require
the correct switch subset AND the fundamental lag. A harmonic is useful
for prediction but counts as an error in identifying d.

## Worlds

Reuse the six handles, two forecasts after 6,000 honest episodes, first
disputed handle, same starting endpoint, fresh four-step futures, and
reversible phase registers. Verify that the measured axis has per-step
flip probability 1/25. Count any setup failure as withheld. Each reading
costs one plus the number of switches toggled, including restoration.
No observation can be purchased twice.

Use seeds 2900000 + 200*i. For i=0..2047 cross eight subsets (i mod 8)
with delays 1..128 (1 + floor(i/8) mod 128) twice. Separately draw
256 more worlds each at d in (1,2,7,100), in that order, i=2048..3071,
still cycling subsets. Vary the task partition with i mod 203. Do not
pass world IDs, preview labels, seed, true delay, role, wiring, control
name or future events to the time learner.

Each of d independent fair signs returns once per d ticks and flips
with probability 1/16 per return. Interleave the signs cyclically.
The measured sign is the current hidden sign XOR the four-step event
and fixed orientation XOR parity of the command on the true subset.
Except for the fixed clock control, commands are fresh private uniform
three-bit draws independent of the untreated sign. Different worlds
and panels use distinct seeded streams.

## Rules and shared error budget

At 64, 128, 256 and 512 readings on the same stream, scan all eight
candidate subsets and all 128 positive delays. For each subset undo
the predicted parity before comparing signs. For separation j, m =
max(0, n-j) and r the number of equal pairs, the repeat score is
3^r / 2^m. It predicts a repeat with probability 3/4 and needs no
process rates. A subset qualifies if any lag scores at least 204800.
Require exactly one qualifying subset. With no unique subset keep
the question open. For comparison also report the leading repeat
score alone, requiring a unique maximum above the same cutoff, and
the one-step rule with just eight subsets and cutoff 1600. The latter
can identify wiring but never claim a hidden delay beyond one.

To distinguish aliases, use exact likelihoods of the chosen residual
word under every candidate delay. For a delay j multiply the j
independent two-state chain likelihoods. Supply the noise law, the
fair initial signs and the return rate, without labels. Discard a
delay if some competitor's likelihood is at least 25600 times its
own. Issue a joint decision only for a singleton. Stop each rule at
its first decision and carry it forward. Record the number of remaining
delays when the subset is unique. Report by checkpoint with 256 primary.

For an incorrect subset, residuals are fair independent bits. Their
lagged differences at a fixed lag are fair innovations. Allocate at
most 8*128/204800 = 0.005 across all such searches including the flat
null. For the true subset under the specified model, allocate at most
127/25600 to rejecting the true lag via any other lag's likelihood
ratio. Use a finite tree bound valid across looks. The combined target
is <1% unconditional joint error per run. The numerical simulation,
model assumptions and formal algebra must be distinguished.

## Held-out use and controls

Freeze the 256-reading joint decision before opening a separate
384-reading panel. Predict sign changes by command parity differences
from starts 0..127, at the chosen lag, one tick and twice the chosen
lag. Use identical starting indices for all three rules. Report
overlapping pairs as descriptive within-world measurements and charge
validation separately. Include empty decisions and report nonempty
decisions separately. Compare with always predicting no change.

For the first 512 worlds also measure all of the following through 512.

- Flat independent fair signs, with the world's original wiring.
- Genuine disconnection with delay seven.
- A disconnected clock with delay seven and extraneous reversal given by
  parity of subset 5 on time mod 8. Compare a fixed cycle of commands
  against private random commands on the same untreated sequence.
- A responsive decoy with subset 5 and delay seven, true task disconnected.
  Require byte-identical observations in a coupled working twin. If the
  receiver is untrusted, preserve both explanations.
- A delay of 129 beyond the menu with the world's original wiring.
  Report every decision here as outside the model.

## Predictions

- At 256 expect at least 60% correct joint decisions on the balanced
  panel, at least 90% by 512. Expect less than 1% joint errors at each
  look. Expect no d=100 identifications through 64 and at least 80%
  correct at 512 in that focused panel.
- At 256 expect at least a 40 percentage point advantage in correct
  wiring over the one-step rule on balanced d>1 cases. On issued d>1
  cases from this panel predict at least 67% fresh accuracy at the
  chosen delay and 47% to 53% at one step.
- By 512 expect at most 1% calls on flat signs, at most 2% false
  connections on the randomized clock and at least 85% false
  connections on the fixed clock and on trusting the decoy. Report
  any failures as measured. No target for the out-of-range stress.

## Next step

carrier: catalytic_tape
geometry: candidate switch subsets and fundamental delays on interleaved streams
tape-native loop: borrow, toggle, read once, uncompute, restore, verify and forecast
repro: python3 -B timescale.py --check
hardware dependency: none
