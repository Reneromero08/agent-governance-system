# The Geometry of Knowability

**Two experiments tie on every input to the Living Formula. One meets a
75% confidence requirement on 25% of draws. The other meets it on 83.33%.**
We can identify exactly what the formula loses in this finite model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

## A pair of experiments you can compare by hand

Take four ports. A hidden translation m permutes them and may flip their
signs. All 384 translations are equally likely. For receiver input ++++,
ask whether the first two translated signs agree. A plan publicly draws
one signed route a independently of m. We observe its implementation
m^-1 a m. Each consistent m gets one vote. Confidence c is the fraction
on the winning side, with a tie scored at 1/2.

A plan's coverage C(t) is the probability that c reaches t before the
draw and measurement. Coverage measures how often we can issue a
qualifying answer. A qualifying answer can be wrong below unanimity.
Each column counts outcomes, with equality included.

| Plan | Distribution of confidence | C(2/3) | C(3/4) | C(1) |
|---|---|---:|---:|---:|
| A | 3/4 at 2/3, 1/4 at 1 | 1 | 1/4 | 1/4 |
| B | 1/6 at 1/2, 2/3 at 3/4, 1/6 at 1 | 5/6 | 5/6 | 1/6 |

Both average 75% confidence. Plan A wins at two thirds, B at three
quarters and A again at unanimity. If each threshold is equally likely,
the best fixed plan B covers 11/18. Knowing the requirement before
choosing raises this to 25/36. The gain is 1/12.

[The atlas](atlas.py) gives exact ticket lists in extremal(). It also
replays the proposed conjugacy-class pilot. Its two coverage triples are
(1/2, 1/8, 1/8) and (5/12, 5/12, 1/12), with E = 1/4, variance 5/48
and Df = 6 for both. The extremal pair above doubles all three gaps.

## What the formula compresses

Let b = 2c - 1 be absolute vote bias. T(s) = C((1+s)/2) is its tail.
For each outcome, integrating the indicator of 0 <= s <= b gives b.
Weighting it by 2s gives b squared. Taking expectations gives

    E  = integral from 0 to 1 of T(s) ds
    M2 = integral from 0 to 1 of 2s T(s) ds
    raw dispersion squared = M2 - E^2.

The [shared formula](../../../../../../_lib/formula.py) uses our experiment's
choices grad_S = max(1/384, raw dispersion), sigma = 0.27 and
Df = tr(B)^2 / tr(B^2), with Df = 0 at the zero matrix. B is the
second-moment matrix of the six conditional pair means, coded as signs.
Pool the public outcomes and matrices before computing R.
For the extremal pair, E = 1/2, M2 = 1/3, variance = 1/12 and Df = 3.
Both give R = (E / grad_S) sigma^Df = 0.03409195604538 to 14 places.

One question's curve determines E and raw dispersion. Df needs additional
information. The routes (2,1,4,3) and (3,4,2,1) share the triple
(1/2,1/2,1/2) but have Df 1 and 2 respectively. The two extremal plans
also have distinct matrices despite equal Df.

## The exact feasible region

[Direct enumeration](atlas.py) partitions the 384 frames separately for
each of the 384 routes. The only confidence values are 1/2, 2/3, 3/4
and 1. Write u, v and w for coverage at the last three. The probability
masses in increasing order are (1-u, u-v, v-w, w).

| (u, v, w) | Routes | Location |
|---|---:|---|
| (0,0,0) | 224 | Vertex |
| (1,1/4,1/4) | 64 | Vertex |
| (1,1,0) | 32 | Vertex |
| (1,1,1) | 12 | Vertex |
| (1/4,1/4,1/4) | 32 | Edge |
| (1/2,1/2,1/2) | 20 | Edge |

Public randomization gives convex combinations because we know which
route was drawn. The attainable triples fill precisely the tetrahedron

    0 <= w <= v <= u <= 1,    u - v <= 3w.

The weights on the first four rows are
(1-u, 4(u-v)/3, v-w, w-(u-v)/3). They sum to one and are nonnegative
exactly under those inequalities. Hiding the route, changing the prior
or buying another measurement changes the problem.

    6 E = 2u + v + 3w          36 M2 = 4u + 5v + 27w
      u = 5E - 6 M2 + 2w          v = 12 M2 - 4E - 7w

**The two raw moments plus the unanimity rate recover the entire curve.**
The scalar R alone loses more information. With E and M2 fixed, every
difference of profiles equals d (2,-7,1), where d is the change in w.
Order the profiles so d >= 0. Since the lower-w profile has u >= v, the
higher-w profile has u-v >= 9d. It follows that w >= 3d and u >= 12d.
Thus d <= 1/12. Equality fixes both triples uniquely, giving the plans
at the top. This bounds the gap at equal raw moments, including the
subset with equal Df. A tie in R alone imposes a weaker condition.

## Can two observers find and use it?

The [protocol](PROTOCOL.md) separates the calibration cases from the
learning experiment. [Each observer](experience.py) measured all public
actions through a reversible simulated tape and learned from 96 distinct
training buttons with 384 frames each. All 196,608 scalar calibration
trials disturbed and restored the tape. Responses were cached for reuse.
Button vocabularies and coordinates differed. Each observer grouped
identical replies and counted binary outcomes. Both sets of empirical
histograms independently gave all six profiles and the same four
vertices under a shared [hull algorithm](geometry.py).

For prediction, observer A used changes to signs and to the queried
pair over eight lags. B kept their joint frequency distributions.
B's features refine A's. Both use the same [table learner](learner.py).
Each predicts histograms directly. They receive no vertex list and
do not use the recovered hull to choose. These are designed observers
in one family with shared inference rules.

On 512 menus of two weighted plans made from 96 held-out buttons,
123 changed strict preference across requirements. The table reports
mean coverage over three equally weighted thresholds. The last column
restricts to those 123 menus. Test menus reuse buttons and related
actions recur across splits. The results describe this split.

| Rule | Exact profiles / 96 | All | Reversals |
|---|---:|---:|---:|
| Uniform choice | - | 19.35% | 26.18% |
| Living Formula R | - | 25.77% | 29.19% |
| Exact signal E | - | 28.45% | 30.80% |
| Exact unanimity | - | 26.22% | 23.39% |
| Best fixed choice per menu | - | 28.50% | 31.04% |
| Best possible by requirement | 96 | 29.45% | 34.97% |
| A without question | 15 | 22.84% | 32.53% |
| A | 69 | 27.61% | 33.64% |
| B | 72 | 27.81% | 33.78% |
| A teaches fresh B | 65 | 27.14% | 33.50% |
| A teaches fresh B, shuffled | 9 | 18.62% | 26.25% |
| B teaches fresh A | 71 | 27.35% | 33.80% |
| B teaches fresh A, shuffled | 8 | 19.11% | 25.83% |

The exact baselines have the full partition information. Ties split
credit. R is rounded to 12 places for decisions. Other comparisons
use exact fractions. [Results](results.json) include per-threshold
coverage, regret, 24- and 96-frame prefixes and hashes. Each prefix
model matched just one profile. A and B chose identically on 1,404
of 1,536 decisions, counting a tie as a separate choice.

Fresh recipients trained on a teacher's forecasts for 96 paired
calibration buttons, with zero local answer labels. Correct pairing
helped in both directions. The shared vocabulary of confidence and
the paired examples do part of the work. The shuffled control preserves
the teacher's set of forecasts.

In a separate **exploratory** check, an already trained student used a
lesson only to fill missing summaries. A gained 3 exact profiles and
0.0046 percentage points of coverage. B gained no exact profiles and
0.0881 points. Successful teaching to a fresh student left little
evidence of cumulative improvement in these trained students.

## Verification and limits

[Lean](Knowability.lean) checks the packed signed model, finite census,
rational vertex equivalence, moment and inverse identities, bound,
unique extremal profiles, tickets and dimensions. The theorem
no_formula_decoder rules out recovering certainty even from both raw
moments, the verified dimension and fixed sigma. Real mixtures follow
from the affine argument above. The kernel uses integer numerators.

The packed model averages signs over commuting maps. Consistent frames
are translates by those maps, as in [Discovery](../discovery_law/Discovery.lean).
Averaging their signed action on the six pairs gives an orthogonal
projector. Uniform sign products have identity second moment, so the
projected second moment equals that projector. Python independently
counts literal replies and constructs the matrices from conditional votes.

[FormalGen](verify.py) checks the Lean source, proof dependencies,
typed connection and numerical witnesses, and reproduces both receipts.
It binds the empirical run to the proof files. The Python implementation,
interpretation of the packed representation and learning results remain
outside the kernel proof. Q31 and Q34 remain open beyond this family.

## Reproduce

Use Python 3.11+, NumPy, the Lab's managed disk scratch and Lean 4.35.0.
Run these commands from this directory. Only the respective --write
options replace the stored report or receipts.

```sh
python3 -B -m unittest -v test_knowability
python3 -B run.py --check
lean Knowability.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Hold out entire action families. Give the two observers complementary
evidence under equal budgets. Compare the gain from an imported lesson
against the same cost spent on fresh local evidence, including shuffled
lessons and blind controls. Measure regret on fresh menus.

carrier: catalytic_tape
geometry: confidence distributions from publicly randomized signed probes
tape-native loop: borrow, disturb, sense, invert, verify and compare decisions
repro: python3 -B verify.py
hardware dependency: none
