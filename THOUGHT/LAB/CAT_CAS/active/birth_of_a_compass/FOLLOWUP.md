# Choosing a missing reference | follow-up design

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: identify useful new access when old evidence is exhausted
BRANCH_STATUS: OPEN
OFF_MOONSHOT: engineered disconnected routes and a restricted sensor

The main sweep found that a full shared reference settled all 1,033 open
questions even when selected randomly. That test demonstrated the value of
new access but could not discriminate strategies. This follow-up was designed
after seeing that result. Keep the first sweep intact.

## Make the choice consequential

Split the four hidden ports at random into two blocks. Sample four distinct
signed routes that each preserve the split, without requiring connectivity
inside a block. Keep the same uniform prior on the hidden frame, the same
sensor, and the same six hidden products plus four A-relative questions.
After all four ordinary actions, focus on the four A-relative questions.

For A versus i, offer the three other ports only. Permit one scalar reading
of m(c) at one of those ports j. The calibration input c is uniform among
the seven representatives allowed in the main test. It is shared across
choices. Charge four trials, one at each dirty phase. No direct reading at
i, no copy of the target input, no uncharged sign convention shared across
frames. Check the certificate even if a strategy chooses badly. As a ceiling
also measure whether buying all three would suffice. When even the complete
panel is ambiguous, keep a pair of translations that disagree on the target.

Learn a table keyed only by how many public routes link i and j in either
direction. Count each route once, ignore signs, and use one pseudocount per
outcome. Train on 128 fresh two-plus-two menus (seed 31101), using all four
port readings to evaluate each permitted choice separately. Freeze. Test
on 256 fresh two-plus-two menus (31102) and 256 one-plus-three menus (31103).
Exclude the main sweep and all repeated menus up to reordering and signed
conjugation. Compare with uniform random, the largest raw link count, a
uniform choice in the same connected component (uniform among alternatives
if isolated), and the exact one-measurement planner. Report paired menu
bootstrap intervals as in the first sweep using seed 31104. Report the
isolated-port results separately. The split label never goes to the policy.

A single sign flip on an isolated coordinate commutes with every available
route and preserves every permitted scalar reading at other ports. Two
hypotheses related by that flip give opposite answers. This is an access
limit in this game. The experiment supplies candidate sensors and tests
selection among them. It does not test invention of a sensor.

## Next step

carrier: catalytic_tape
geometry: four signed coordinates with separate route components
tape-native loop: measure all old routes, select a scalar reference, restore and verify
repro: python3 -B access.py --check
hardware dependency: none
