# Can a reader tell when replay is safe?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels

This is a local prospective plan for a follow-up to
[the local replay experiment](../joint_sampling/LOCAL.md). The old reader
could miss a weak action when the wiring changed. The proposed counterexample
uses balanced middle masks 27 and 23. Separate structural analysis from the
fresh random evaluation.

## Fixed task

Use the previous 70 four-profile populations, 64 new replicates each.
Sample panels with replacement, then sample uniformly among all balanced
realizations of that profile. Hide a uniform permutation of action labels
per run. Draw independent uniform binary invertible maps and three-bit
origins. Couple all methods through the same hidden draws. Use NumPy
default_rng seed 6600000000, reversible borrow seed 6600000001, paired
bootstrap seed 6700000000. Charge one unit per individual attempt, 288 per
run. As before, score a correct answer +1, wrong −9 and deferral zero,
then subtract attempts / 640.

The reader is given the family, price and sensor rules. It sees only the
outcomes at its paid commands. Within one panel an action permits a packet
of four distinct commands and the complementary four at a later purchase.
No peeking between commands in a packet. Discard a panel on transition.
Keep the old transition requirement. Establish a repeated profile, a new
unresolved profile or a final recommendation before leaving each panel.

## Predictions and controls

1. Compare the old local reader and the early sweep with a planner minimizing
   expected packets to establish each transition under independent maps per
   action. Keep all possible compatible explanations. Compare with a restricted
   planner that commits to classifying one action at a time. Minimize expected
   cost without a horizon, then stop at the common cap. Break ties by action
   index then packet mask.
2. Primary test uses independent maps per action held through both packets.
   Require zero wrong decisions, at least 90% of 320 useful upgrades detected
   and a positive lower 95% paired interval for mean packet savings over
   early sweep. Use 10,000 percentile resamples of 64 whole replicate blocks.
   Report costs, errors and abstentions separately. Also test a shared map
   per panel and a hidden switch from shared to separate after three panels.
   Origins are separate by action throughout. No retuning.
3. Stress test with a fresh independent map and origin for each packet, even
   the complement. Count detected impossible readings as abstentions. Look
   for silent errors. Derive what can still be certified under arbitrary
   such changes. Try a conservative reader that sees at most one packet of
   four per action per panel and answers only on forced evidence. Compare
   with changing the instrument to allow seven distinct commands in one
   purchase under the same attempt budget. This is a change of capability.
4. Exhaustively check the eight-path command geometry and give a paid example
   with opposite correct recommendations. Check the dependence on packet
   width for certainty about the extra action. Distinguish logically possible
   histories from probable ones. Independently check charges and evidence.

## Next step

carrier: catalytic_tape
geometry: observable subsets of losing paths under hidden affine maps
tape-native loop: borrow, measure paid packets, restore, check possible histories
repro: python3 -B run_checks.py check
hardware dependency: none
