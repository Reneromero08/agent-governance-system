# Which comparisons can change the answer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language

After every smaller measurement has been excluded, a matching
two-tap fragment and three-tap fragment give a minimum. The cost
of trying them tells us how many comparisons can fit. It does
not say how many different five-tap solutions they could find.
Many different pairs of fragments can make the same solution.

## A small experiment the learner can run

On the [first fresh problem](last_layer.py), the parent reached a
layer of 6,216 pairs and 227,920 triples with 40,224 visits left.
The index loaded 4,096 pairs and probed 36,128 triples. It failed.
An extended scan of the same layer succeeded after 117,183 visits.
Only the sizes, limits and binary contrast entered program search.

The [inference procedure](counting.py) fits a filter and counter to
an identity measurement bank. On these small banks each possible
five-input target can be tried directly. Among 16 supplied programs,
only one predicted every count. Keep disjoint fragments and count
distinct XOR masks. For example, on eight inputs the same partial
search had 48 disjoint comparisons, six different participating
pairs, 12 different participating triples and 19 reachable targets.
The instrument observed 19. Twelve new shapes and orders agreed.
The direct challenges took 133,423 probes.

Next, the reader applied that model to 48 small proxy problems
of widths 10, 12 and 14. It priced 64 orders on each problem,
using 4,576,512 fragment comparisons. A single fixed order and
seven conditional alternatives competed on mean coverage. Mean
training coverage was 20.27% for the parent, 56.31% for the best
fixed order and 59.26% for the selected rule. These are coverage
fractions for the small identity worlds, not transfer estimates.

The [rank vocabulary](rank_orders.py) contains lexicographic order,
reversals, reflection and strides coprime to the stream length.
The selected policy loads the last pairs in lexicographic order.
If at least two thirds of the pair stream fits, the probe order
steps through lexicographic ranks with a coprime stride starting
near 0.414214 times the stream length. Otherwise it probes triples
in colexicographic order, comparing their largest element first.
The best fixed rule always uses that second branch. I supplied
the program grammar, optimizer, sizes, training distribution,
memory interface and trigger for a possible change. The system
selected the counter, permutations and branch from those choices.

The learned rule still missed the initial witness. On the next
99-input development bank the earlier reader exhausted 65,536
visits. The replacement took 24,017. Both development minima
are five. The [weight update](embed_order.py) changed 2,096 of 2,097
parameters using 2,232 gradient rows. All 1,116 numerical targets
reached tolerance 3e-12. The rule, statistic and fixed comparison
use 16 new quaternary response digits in the same model. Decoding
needs the inherited weights, interpreter and prompts. Deployment
uses the selected rule. It does not re-estimate coverage online.

## A separate check of extrapolation

I derived the following count after freezing the model, before
scoring. It is a diagnostic, unavailable to the learner. Suppose
there is a unique five-tap solution placed uniformly among m taps.
Write its sorted indices as a < b < c < d < e, starting at zero.
With the fixed program the best chance is to load (d,e) and probe
(a,b,c). No other pair comes later and no other triple comes
earlier. If any split works, this one must work.

For each middle index c, at most i stored pairs lie strictly above c.
There are C(m−c−1,2) possible such pairs. They form a suffix of
lexicographic order. The triples whose maximum is c form a block
of C(c,2) starting after C(c,3) triples. With a probe prefix of j,
the number of five-input solutions covered exactly is

    sum over c of
        min(i, C(m−c−1,2)) × min(C(c,2), max(0, j−C(c,3))).

Divide by C(m,5) for the exact chance of recognizing a uniform
unique solution. For two independently uniform shuffled streams
the ten candidate pairs have ten distinct complementary triples.
The number h of those pairs in the index is hypergeometric.
Given h, the probability that the probes miss all partners is
C(y−h,j) / C(y,j) for a triple stream of size y. Average over h
and subtract from one. These are ideal shuffles. The implemented
reference uses two seeded, constant-space pseudorandom permutations.

| Width | Fixed rule | Ideal shuffle |
| ---: | ---: | ---: |
| 96 | 80.42% | 95.65% |
| 112 | 58.18% | 66.82% |
| 120 | 47.11% | 49.58% |
| 124 | 41.72% | 41.82% |
| 125 | 40.38% | 40.00% |
| 128 | 36.44% | 34.85% |

With the frozen budget the learner switches to the fixed rule at
112. The fixed rule first beats an ideal shuffle at 125 across
the checked widths of 96–129. This comparison does not locate
the best switch between the two learned branches. A graph can
have multiple solutions, and the order of inputs may be informative.

[Lean](Progress.lean) checked the overlap identity, full cardinality
condition, XOR lookup and equality of membership in the two target
descriptions. [Three additional lemmas](Placement.lean) cover the
extremal ranks given their ordering premise and two prefix bounds.
[FormalGen verification](placement.json) used the live kernel.
The separate [audit](verify_placement.py) checked 941,920 large
permutation entries and 301 exact small calculations. Python still
supplies the rank implementation, the extremal ordering premise,
the counting argument and the empirical search results.

carrier: catalytic_tape
geometry: unresolved response families and redundant decompositions of each candidate measurement
tape-native loop: carry the uncollapsed response family and write policy through borrowed bytes, reverse and check the digest
repro: python -B run.py check
hardware dependency: none
