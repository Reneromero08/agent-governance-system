# Can several observers share their spare capacity?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

Follow the [single observer result](../observer_capacity/PACKING.md)
at `676a2144`. Preserve exact decoding, the full transcript constraint,
arbitrary adaptive binary predicates, two private settings, and up
to f inverted replies. Charge all installed copies. The planner gets
a reliable table of possible letters in anonymous local alphabets.

## Predictions before the run

Test at least two coordinate observers and a collection of ordinary
peers. Every peer has a distinct tuple. At observer i it produces
letter i of its tuple. A different observer j as the target can
produce either the fixed baseline letter or any coordinate letter.
In the second case draw j -> i. While j remains possible, the
identical-transcript rule can prevent i from distinguishing peers.
Ordinary receivers see only one external letter. Every nonzero
single-coordinate tuple must occur. Allow other tuples, from none
to the complete product. Use even alphabet sizes k_i >= 2.

Write X = 2f+2. Try two widths per coordinate.

* Leave it for its turn in an acyclic order. Pay b_i, the smallest
  c >= X with 2^c minus twice the radius-f ball volume at least k_i.
* Rule out its own family before using its coordinate. Pay h_i,
  the larger of X and f+1 plus ceil(log2 k_i).

Predict that with N ordinary peers the minimum installed stock is

    N(2f+1) + sum b_i + min over cycle-breaking sets F of sum_{i in F}(h_i-b_i).

The last term is a weighted directed feedback vertex set. Compare
[the earlier cycle study](../collective_obstruction/README.md),
where the cost was paid on other families. Here the extra width
could depend on both the alphabet and the permitted errors.
Try to defeat this price by reallocating copies to ordinary peers
or interleaving the questions. Seek a Lean argument for the
order obstruction via FormalGen. Separate the formal scope from
the proof on paper and the program checks.

For six letters per coordinate predict one extra copy per removed
vertex for f = 0 and 1 and zero at f = 2. In particular a 6 x 6
full grid with one possible inversion should need 116 copies with
one arrow and 117 with both. Try the same individual widths on
both. Keep the two private settings of each observer in the task.

## Tests

1. Infer the observers and edges under shuffled names. Use every
   labeled directed graph without loops on two through four
   observers and check costs at zero, one and two inversions.
   Compare subset enumeration against a separate order calculation.
   Include graph pairs with identical observer counts, alphabet
   sizes and degree data. Measure whether these summaries suffice.
2. Test sparse and full grids, mixed even alphabet sizes, and larger
   graphs. Check all continuations symbolically or exhaust the
   fault patterns, reporting which was used. Exhaust all labels
   and all single faulty copies including unused ones on the full
   6 x 6 contrast under two fresh namings. Check that a policy
   optimized for one direction really can fail in the other panel.
3. Cross-check small prices by independent adaptive game search
   using the surviving supports. Include controls for a missing
   axis witness, a duplicated tuple and out-of-scope geometry.
   Use the catalytic tape to transport records and policies.

This experiment studies deployment after a reliable calibration.
Calibration cost, runtime of planning and the optimal number of
questions actually asked are separate objectives.

carrier: catalytic_tape
geometry: directed overlaps between coordinate observers and a fault budget
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
