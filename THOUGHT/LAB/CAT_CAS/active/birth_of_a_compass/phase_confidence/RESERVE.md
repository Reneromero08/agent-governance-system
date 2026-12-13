# Can a reader earn trust again after the clock moves?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel

Follow-up fixed after [the first comparison](summary.json) and before
seeing the new trials. The original score and its failures stand. On
the 173 disputed cases the first reader released 112 correct moves
with a stable clock and 11 with a shift after the 64th probe. Late
predictive gains were similar. A poor prediction can deplete an
account and slow down later challenges against a wrong dictionary.

## Paired change to the stopping rule

Keep the same training, forecasts, queries and per-run 1% risk limit.
Compare one account with five equal allocations, the first available
after 32 rounds, the next four after rounds 64, 96, 128 and 160.
They all receive the same subsequent factors for each tested map.
Exclude that map when any of its accounts grows by a factor of 500.
No free resets. Use the minimum cumulative log balance at the five
eligible start times to compute the largest gain. Record both rules
without choosing between them after the fact. Simultaneous coverage
is across outputs and times of **one preselected rule** on one run.

Use 240 new uniform histories, 60 each of lengths 4, 10, 16 and 18,
fresh local permutations, messages, uniform allowed maps, offers
from the original boxes and new 192-round schedules. Seed 792314.
Keep every case, including immediate waits. Analyze the cases needing
calibration separately. Report paired gains and losses in correct moves,
wrong moves, deferrals and coverage before registration. A useful
recovery must improve correct releases on disputed shifted cases.
Report the stable-clock tradeoff regardless of direction.

## Channels

Use clock and erased from the [original protocol](PROTOCOL.md).
For shift choose the change time uniformly from 48, 64 and 80, and
the displacement uniformly from 1 through 10. Hide both. Also
compare stable phase with a one-to-one recoding, multiplying every
tag by three modulo eleven. This preserves all information but breaks
the predictor's assumption of four consecutive high tags in unit
steps. Hold the paid partners and the translations fixed.

## Is cyclic order essential?

In the stable and recoded streams compare the cyclic predictor with
a more flexible fit that may assign any four tags to the first mode.
Number tags by order of first appearance so renaming preserves the
input exactly. Predict uniformly on tags not seen at the preceding
fit. In a training window, for each map select the four largest tag
likelihood ratios, breaking ties by first appearance. Break equal
chart likelihoods by index. Use the same 32-round training cadence,
64-round window and conditional test. Verify the common input sequence
for every pair, then score it once. Report positive or negative
predictive gain over uniform after training and when the conditional
test allows transfer. This probes the contribution of a supplied
ordering versus the recoverable association with a tag.

## Next step

carrier: catalytic_tape
geometry: dictionaries partition each next reply into four neighbors and seven other symbols
tape-native loop: borrow sign bits, apply pi shifts, extract phase and readings, undo and verify
repro: python3 -B run_confidence.py check
hardware dependency: none
