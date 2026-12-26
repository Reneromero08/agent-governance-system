# Can the Compass recover the prime powers without an arithmetic interface?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This calibration experiment resolves a decision about which comparisons
to buy. Freeze before measurement. The [previous search](../new_measurements/README.md)
knew the stage widths, division operation and shift model. Here a learner
receives a rectangular table of anonymous bits and later a callback for
a single bit of a new row. Supply no width, shift, prime list, incidence
graph, cost per width, direction of agreement, target answer, seed or
frequency ordering. Use independent column permutations and polarity flips
per device. The learner can use generic Boolean operations, indexing,
bit sets and counts. Keep the arithmetic in the simulator and evaluator.

## Task

Find a fixed subset from which all outputs can be predicted. On fresh
rows buy a subset of those bits and predict **every** button, including
the unpaid ones. Score whole rows, wrong bits, abstentions, and number
of paid comparisons. Count calibration separately. Every comparison is
one unit here. Where the previous apparatus is used, record pulses too.

For each possible pair of inputs, learn any deterministic two-input
truth table consistent with the training rows. Require all four input
combinations to occur and both inputs to matter. Keep buttons lacking
such an explanation. Try to compile the remaining readings from them
in a forward pass repeated to closure. Abstain on constant or duplicated
partitions (including complements), or unresolved cycles. On the kept
buttons, learn which values of one determine the answer to another.
Two buttons with three observed combinations are classified as related.

Compare a fixed purchase of the kept set with adaptive purchases. Among
unknown kept buttons select the one with the largest worst-case number
of immediate implications on other unknown kept buttons, breaking ties
by their sum then by anonymous order. Also run anonymous order with
the same propagation as a baseline. Contradictions cause abstention.
Never reveal unpaid bits to correct predictions. Replay each policy from
its paid observations.

## Matched devices

Use seeds 872101 through 872108. The main panel is all widths from 2
through 97. A reading is agreement at that width for a shift D and
invertible first term, then possibly inverted. Evaluate the learned set
against the prime powers and the relations against common underlying
primes only after fitting. Use these training conditions.

* Rich uses 2,048 shifts, sampling the exponent of each relevant prime
  independently and uniformly from zero through its greatest represented
  exponent. This is a designed source of variation, not knowledge given
  to the learner. Short uses its first 96 rows.
* Uniform uses 2,048 uniform integers from 1 through the common multiple
  of the panel (the least common multiple).
* Scrambled independently permutes each Rich column among rows, keeping
  every single-button frequency exactly.
* Replacement replaces 94 by the independent width 101. Keep the same
  number of handles. Fit afresh on 2,048 rich rows without a count hint.

Each intact test panel uses 256 fresh rich rows, 256 fresh uniform rows
and, for every represented prime power, both that power and its immediate
predecessor on the same prime axis. Include 1 for a first power. Exclude
the witness patterns from training and exclude training patterns from
fresh tests. Repeated witness endpoints count as repeated tasks. Use
identical tests across the four main conditions. Independently score
the replacement panel. Treat Scrambled as a training control with intact
tests. No refitting from scores.

Primary success requires the exact fixed set, exact relations, perfect
reconstruction and fewer adaptive purchases than the fixed set on every
Rich device. Report when another rule performs better. Test the fixed
set claim mathematically and measure where short or ordinary calibration
breaks. No claim of an optimal adaptive decision tree.

## Transfer to the apparatus

Reuse the first Rich calibration table and its private wiring. On the
twelve original sums use [the previous paired apparatus](../new_measurements/rig.py)
with independent scrambled pulse labels for each side and width, seeds
873001 and 873002. Screen each handle once on zero shift and remove those
with no root. Recompile using the restricted table only. On each source,
predict the full usable panel at the historical shifts P and 59P, where
P is the product of primes through 53. Purchase only selected comparisons
before prediction. Audit the remaining readings separately. Report the
screen, calibration, deployment and evaluator costs. The training table
is simulated directly, with no claim that its generation is free.

This task tests discovery of **which anonymous readings are essential**.
Anonymous permutations need not identify the numerical name of a prime.
The shapes and the provision of matched training rows are assumptions.

carrier: catalytic_tape
geometry: anonymous binary partitions of shifted primitive sums
tape-native loop: borrow, disturb, extract, restore, learn, query, replay
repro: python3 -B experiment.py --check
hardware dependency: none
