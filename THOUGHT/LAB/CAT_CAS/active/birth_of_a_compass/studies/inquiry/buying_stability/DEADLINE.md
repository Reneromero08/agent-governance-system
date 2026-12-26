# Does one uncertain observation help near a deadline?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels

Follow-up planned after [the main results](results.json). The price planner
identified 275 of 320 useful upgrades after a generator change. All
8,960 traces matched a rule that forgets incomplete transitions. We
inspected those misses before choosing the following intervention.
Keep both original banks and criteria unchanged.

## Changed objective

Design for the probability of reaching a conclusive decision before
the 288-attempt limit. Break numerical ties by expected price, including
the old fee of seven per protected reading. Include the option to
defer when no affordable continuation helps. Every answer still
requires unanimous support. Use the old balanced panel law for planning.

Compare two memory capacities. Zero retains families describable by
fully identified profiles. One allows one additional face constraint.
Their closures have 42 and 303 unresolved families respectively. A
reader can leave after any purchase. If the updated family fits its
memory it uses it, otherwise it can forget this panel. A terminal
decision always fits. Compute continuation values separately for
each fixed population. Select at each state using uniform weights
over remaining populations, conditional on the current panel's
observations. Resetting these weights ignores probabilistic evidence
in earlier panels and the time spent reaching the state.

The primary policy uses one face and uniform weights. Compare against
zero with the same objective, the original price planner, Resolve and
the earlier seven-command tree. Also test weighting each upgrade
population 13 times as heavily, so both answers have equal initial
weight, at both memory capacities. Treat these as secondary tests.

## Fresh verification

Use two independent banks of 64 complete replicate blocks per generator
(128 blocks and 640 useful upgrades in total per generator). Keep the
two observation laws and the same pricing. Seeds are 7000000000 and
7100000000 for balanced, 7200000000 and 7300000000 for shifted draws,
plus one for each tape. Use 10,000 paired whole-block percentile
resamples with seeds 7400000000 and 7500000000, respectively.

On shifted draws, require zero errors, at least 576 of 640 useful
upgrades recognized, and a strictly positive lower paired 95% interval
for the change in overall correct decisions against the original
adaptive reader. Report the same measures on balanced draws. Test
the contribution of memory separately against Zero. Require at least
one partially informed reset and a strictly positive lower interval
for that incremental coverage gain. Report net score even on a loss.
These are fresh replications on known generator families. No further
tuning on the new outcomes.

## Next step

carrier: catalytic_tape
geometry: families described by exact profiles with at most one extra face
tape-native loop: borrow, measure, restore, compress the evidence and price the remaining time
repro: python3 -B run_stability.py replay
hardware dependency: none
