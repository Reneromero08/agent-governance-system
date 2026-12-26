# Does the new instrument have to remember yesterday's wiring?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns

This is a follow-up after the [warning failures](replay.json). The
preceding test changed the command map between panels. Retaining
directions across panels could produce a wrong answer without an
alarm. We inspected all 70 balanced middle splits on the original
first and last axes. The 64 ordinary splits have zero or two losing
paths per action. When two or three actions can lose, their pairs
have a common XOR difference within that panel. The six remaining
splits align with a first question. Only one action can lose and
it has four losing paths. This structural observation motivates the
test. The learner receives the rule and must acquire the local evidence.

## New evaluation

Repeat all 70 four-pattern supports with 64 fresh replicates. At
each reset pick one profile uniformly from the four and a fresh
balanced middle split uniformly among **all** realizations of
that profile. Include aligned splits. They leave two actions perfect,
so every two-action recommendation can still attain eight there.
Keep the threshold, fees and budget. Use seed 6400000000 for inputs
and 6500000000 for 10,000 paired bootstrap samples by replicate.

Draw a new invertible binary linear map every panel. Use independent
uniform origins for the three actions. For a stress test redraw the
map separately for each action on a panel. Score that arm separately.
An address is always held fixed within an action across both packets.

Use the earlier decision tree. Clear calibration when moving to a
new panel. On the first unresolved action try commands 0,1,2,3. If
all succeed, pay for the complement. On the first evidence of a weak
action use the following rule on the remaining actions of this panel.

* One failure on the first four means that set already splits the
  losing pair. Reuse those commands.
* Two failures reveal the difference. Construct a four-command
  transversal of the associated pairs.
* Four failures can occur only with the two other actions perfect.
  Any four commands suffice there.

Compare with stopping a sweep on its first failure and with carrying
the two learned directions across resets. Score the guard separately.
Require zero incorrect answers on the new shared-map test, at least
90% correct among useful upgrades, and a positive lower paired score
endpoint against the early sweep. Check whether the local cost ever
exceeds that sweep on the same sequence. The stress arm tests the
limit of sharing within a panel. Keep errors and abstentions distinct.

## Next step

carrier: catalytic_tape
geometry: parallel pairs of losing reply paths inside one hidden panel
tape-native loop: borrow, challenge, restore, redesign the current trial and reset
repro: python3 -B run_sampling.py check
hardware dependency: none
