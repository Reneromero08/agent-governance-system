# Can a reader discover the surviving relation without a list of failures?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock

Register before measuring. The [parent](../lost_origin/README.md)
at `e54765fb` supplied candidate failure laws, a cyclic order and
a reduction by rotations and reflections. Remove those three aids.
Carry a family of compatible maps between private names. This is a
calibration experiment. No recovery of a particular hidden landing
is requested.

## Access

Keep 22 sites, eight uniform highs, two laps of eleven, 12 independent
ordinary readings per site and a mark for at least three hits. A high
site hits with probability 30/67, a low with 2/67. Use a new word
and motion per trial. On shared trials the second reader gets the
first component half the time, otherwise the remaining component.
Give each side an independent, fixed permutation of its eleven site
names per panel. Return only anonymous pairs of masks to the learner.
Hide the order of the following five sources in every panel.

* Turn. Uniform starting site and a fixed direction.
* Flip. Also reverse with probability one half.
* Stride. Uniform start and independent uniform nonzero step modulo 11.
* Shuffle. Uniform permutation of all eleven sites.
* Free. Independent uniform eight-subset for the second reader.

The learner knows only the alphabet, the pairing, exchangeable single
laps, a search grammar of one-, two- and three-site products and the
hypothesis that a regularity may extend by bijections. Give it no
clock arithmetic, groups, lookup tables, physical probabilities, case
names, candidate counts of maps, feedback on its forecasts or examples
from other cases. Check independence from those modules. Raw laps are
rich readings. We will also study how many *individual* sensor readings
are necessary for an exact distinction. Keep those questions separate.

## Discovery rule

Use the empirical dependence of the two numbers of marks as the
simplest permutation-invariant test. Compare total variation against
the product of empirical marginals with a 9/sqrt(n) threshold. With no
detected dependence pass independence. Otherwise start with every
bijection. For each subset order remove all lower incidence directions
on both sides. Whiten by the scalar variance on that subspace from the
two empirical weight histograms. Keep singular values above
4 sqrt(number of subsets / n). These are heuristics, with no error
guarantee. Use the polar factor of the retained part.

At the first active order, retain bijections sending every subset
to a subset with aligned singular coordinates (cosine greater than
one half). Enumerate by incremental consistency, capping at 4,096
answers and 200,000 search nodes. On failure or overflow retain the
previous family and mark the refusal. At a later active order with
a finite list keep maps with normalized polar trace at least 0.82.
An empty refinement also preserves the earlier family. Carry the
uniform law on survivors, using a symbolic uniform law on all maps
if no arrangement is learned. Save predictions with the same data
truncated after each order, including counts alone.

## Population and falsification

Predict that Stride and Shuffle are identical to any adaptive query
using at most five individual binary readings on a fresh word.
Test whether six suffice and whether the distinction is a relation
among triples. Check Turn against Flip too. Recover the population
families by the same incidence search with exact moment information.
Report all additional compatible bijections. Test whether three-site
information suffices for arbitrary changes of wiring by constructing
two laws of random permutations with identical restrictions through
three but different four-site effects. Restrict claims about a learner
with full laps accordingly.

## Fresh predictions

Run eight independent panels with all five cases, using prefixes of
8,192, 32,768 and 131,072 lap pairs per case. Charge 264 binary sensor
readings per lap pair. NumPy default_rng seeds begin at 792370 for
private permutations, 792371 for hidden case order, 792372 for trials
and 792373 for tape, followed by panel and relevant slot or chunk.
Generate trials and pay the tape in chunks of 4,096. Lock all
predictions and evidence hashes in Git before joining to truth.
Do not tune on these panels.

In transfer, give the recipient a new power. Set the first component
to a chosen four- or five-site high mask. Fill the remaining highs
uniformly on the other component. The recipient predicts the full
latent high mask on the blind component before its sensor noise.
Supply the same generic physical decoder to every learned family for
this new task. Mix a transformed input with a uniform remaining mask
in equal parts. For independence use the blind marginal. Give the
decoder no actual map, stride, hidden labels or calibration replies.

Score every one of the 330 and 462 interventions by exact expected
multiclass Brier loss. Compare counts, up through pairs, up through
triples, the unconditional marginal and the full-information ceiling.
Report both the predictive difference and exact family recovery.
Primary test is positive improvement from triples over pairs for
Stride, with Shuffle and Free as negative controls. Also report any
cost of forgetting direction on Turn. A large sample requirement,
an unidentifiable order or a failure to generalize counts as a result.

## Next step

carrier: catalytic_tape
geometry: relations among small subsets of two anonymous eleven-site panels
tape-native loop: borrow, disturb by pi, extract noisy readings, reverse and verify
repro: python3 -B run_stride.py check
hardware dependency: none
