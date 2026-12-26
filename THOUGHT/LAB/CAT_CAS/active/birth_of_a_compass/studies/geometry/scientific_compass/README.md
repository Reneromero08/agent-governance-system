# The Birth of a Scientific Compass

**The best experiment can depend on how certain the answer needs to be.**
A switch helped on some menus. The first test of 512 new menus found no
strict reversals. An exhaustive follow-up located them in 3.20% of the
ordinary ten-port matching menus under equal weighting. The gain was
concentrated in that small fraction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

## One decision, two answers

Suppose an observer must choose two probes before measuring anything.
The public buttons swap ports. The hidden translation permutes the ports
and may reverse signs. A measurement reveals how the same button is wired
in the receiver's coordinates. Ask whether ports 1 and 4 agree in the
first frame. Each compatible translation is equally likely and gets one
vote. A majority of exactly two thirds qualifies at the lower requirement.

In the six-port example A swaps (12)(34)(56), B swaps (24), and C swaps
(16)(23)(45). Each by itself always gives a 50:50 vote. Exhausting all
46,080 signed translations gave the following results.

| Plan | Compatible votes per reply | Mean accuracy if forced to choose | At least 2/3 | Unanimous |
|---|---|---:|---:|---:|
| AB | Half 16:0, half 8:8 | 75% | 50% | **50%** |
| AC | One quarter 12:0, three quarters 8:4 | 75% | **100%** | 25% |

The most accurate guess on average is a tie. AC always supplies usable
evidence at the lower requirement. AB is twice as likely to settle the
question completely. If both goals occur equally often, the best fixed
plan covers 62.5% of decisions. Choosing AC for two thirds and AB for
unanimity covers 75%, a gain of 12.5 percentage points.

These scores measure how often the requested standard is met. For AC
at two thirds the answer is always issued, and it is correct 75% of
the time. An incorrect answer remains possible until unanimity.

## What the formula gets right and misses

We kept the [original Compass definitions](../../../PROTOCOL.md#L88).
E is mean absolute vote bias. Dispersion is the standard deviation of
its magnitude, floored at the inverse number of frames. The participation
dimension Df comes from the second moment of the conditional means of
all pair votes. The compression parameter is 0.27.

| Pre-purchase measure | AB | AC |
|---|---:|---:|
| E | 0.5 | 0.5 |
| Dispersion | 0.5 | 0.288675 |
| Df | 5 | 4 |
| Living Formula R | 0.001435 | 0.009205 |
| Information about the question, bits | 0.500000 | 0.311278 |
| Probability two compatible votes disagree | 0.250000 | 0.333333 |

R favors AC by sqrt(3)/sigma, about 6.42 times. Even changing sigma
anywhere in (0,1] keeps this ordering. Lower dispersion rewards the
plan offering some evidence on every draw. The certainty goal prefers
the plan whose strongest outcomes are more frequent. Taking log R also
preserves the order. A fixed ranking cannot get both decisions right.

This is a scope test of the [shared scalar](../../../../../../_lib/formula.py)
with these inputs. We compare mutual information between replies as a
coupling proxy, the excess of joint over individual question information,
and expected dissent from an independently sampled compatible alternative.
These are related to Q6 and [Q32's earlier controls](../../../../../../FORMULA/baselines/v1/questions/critical_q32_1670/reports/Q32_NEIGHBOR_FALSIFIER_DATA_TRAIL.md#L27).
The experiment makes no identification with IIT Phi or the semantic
neighbor test J. On silent singles the excess equals joint information.
More generally it may be negative.

## First test on unseen worlds

The [protocol](PROTOCOL.md) predates the fresh draws. Two training
streams each received 384 six- and eight-port menus. A public feature
describes whether sign conflicts force balance and, otherwise, the number
of distinct images of the query and how many ports they occupy. The
[observers](observers.py) learn a histogram of confidence for each feature
from measured replies. They receive no hidden translation, exact rank or
test rewards. At choice time the two specialists always maximize the
learned tail at their assigned threshold. The adaptive observer evaluates
the same table at the announced threshold. The researcher supplied the
features, the comparison of tails and the two objectives.

All methods have the same choice of AB or AC. Exact baselines can use
the complete prior. The best fixed benchmark can choose differently on
each public menu, but must keep its choice across the two goals. Ties
are averaged. The oracle can optimize separately for each requirement.

| Average coverage over both goals | 384 matching menus | 128 unrestricted menus |
|---|---:|---:|
| Uniform choice | 23.15% | 94.92% |
| Strongest coupling between replies | 20.02% | 96.48% |
| R | 34.58% | 95.31% |
| E / dispersion | 38.69% | 99.22% |
| E alone | 39.22% | 99.22% |
| Question information | 39.22% | 99.22% |
| Least expected dissent | 39.22% | 99.22% |
| Fixed two-thirds specialist | 39.16% | 99.22% |
| Fixed unanimity specialist | 38.74% | 99.22% |
| Adaptive, first stream | 39.13% | 99.22% |
| Adaptive, second stream | 39.19% | 99.22% |
| Best fixed choice per menu | 39.22% | 99.22% |
| Adaptive oracle | 39.22% | 99.22% |

The primary comparison was negative. Relative to the best fixed choice,
the first adaptive observer lost 0.093 percentage points on matchings
(paired menu bootstrap 95% interval -0.161 to -0.039) and tied on
unrestricted menus. No sampled menu strictly reversed the two optima.
The adaptive observer changed plans or ties 11 times on matchings.
It reached 41.12% coverage at two thirds with 97.61% accuracy among
issued answers, and 37.14% coverage at unanimity with 100% accuracy.

The independent observers disagreed on 14 of 2,048 decisions across all
four thresholds. Changing signed coordinates and swapping option order
changed zero decisions after alignment. This is a limited Q34 transfer
test with a shared representation. The [primary report](results.json)
includes denominators, realized trials, intermediate thresholds, wrong-goal
and shuffled controls, and the frozen training counts.

## Follow-up census

The [census design](CENSUS.md) was added after the negative primary
result. It covers only the ordinary, untwisted matching family up to
common signed recoding. It excludes independently twisted wires and
unrestricted permutations. With one perfect anchor and one question
fixed by symmetry, 8,730 distinct legal alternatives give 38,102,085
unordered choices of two alternatives. We evaluated 89 classes of
alternatives and counted the choices with their exact multiplicities.
The weighting code also matched 2,016 individually counted six-port menus.

| Population | Reversals | Adaptive, first | Adaptive, second | Best fixed | Oracle |
|---|---:|---:|---:|---:|---:|
| Equal weight per menu | 3.197% | 41.68% | 41.85% | 41.51% | 41.89% |
| Original swap-count sampler | 2.113% | 29.07% | 29.26% | 29.12% | 29.34% |
| Reversals only, equal weights | 100% | 61.11% | 64.33% | 52.58% | 64.39% |

Exactly 1,217,952 menus have opposite strict optima. On them the first
adaptive observer gained 8.53 percentage points over the best fixed
choice. Across all menus the oracle's maximum advantage is 0.377 points
under equal weights or 0.216 points under the sampler. Selection of
reversal cases used the evaluator. Their rate matters when interpreting
the apparently large conditional gain.

### Training sensitivity

For the feature with four images across eight ports the first stream
saw 6 qualifying two-thirds outcomes in 13 trials. The second saw 9 in
14. The true proportion in the ordinary ten-port census is 5/8. The
two streams consequently ranked that option differently against one
with a 1/2 chance. Sparse training can outweigh the value of switching.

In a second exploratory check we reconstructed both training tables
exactly from simulated votes, then repeated the same learning rule with
64 new seeds. The larger budget includes each seed's original training
block. Reported gains are percentage points over the best fixed choice.

| Training menus | Uniform mean gain | Seeds ahead | Sampler mean gain | Seeds ahead |
|---|---:|---:|---:|---:|
| 384 | +0.290 | 63/64 | +0.089 | 56/64 |
| 1,536 | +0.344 | 64/64 | +0.142 | 64/64 |

These are training variations on the same known test population.
[Population results](census.json) include every seed's gain and the five
distinct pairs of conflicting coverage profiles.

## Formal and empirical checks

[Scientific.lean](Scientific.lean) proves that for any two plans and two
equally likely requirements, the value of conditioning is positive exactly
when their strict preferences reverse. In that case the gain equals half
the smaller of the two advantages in coverage. It also rewrites the
qualification condition as a bound on opposing votes. For the pilot it
checks the enumerated commuting permutations, allowable signs, moments
of vote bias, threshold counts and the gain. A separate inequality checks
the squared formula ranking given the pilot's reduced inputs.

[Direct replay](controls.py) independently partitions all pilot translations
and 170 further small-world comparisons. It checks the conditional votes,
class sizes, participation dimensions for pairs and prior probabilities.
The fast evaluator averages query images over sign states, using the
[discovery law](../discovery_law/README.md) for the unanimity check.
Equal image weights follow from the symmetry action. Opposing signed
images force balance. Otherwise each unopposed orbit contributes diagonal
weight 1/orbit size to the pair projector. Its trace gives Df.

The tape audit decodes each receiver operation via single-minus patterns,
four dirty starting phases per port and an inverse sequence. The primary
run restored all 1,075,200 scalar trials. A further 460,800 trials covered
384 representative conflicting class pairs. The harness measures all
three buttons for comparison while each plan uses two. This costs 800
scalar trials per ten-port decision, or 1,200 for an evaluation panel.
The census totals and extra training seeds are mathematical computations.

[FormalGen verification](verify.py) replays both reports, kernel-checks
the declarations and links the two threshold counts to the switch value
with an exact rational boundary witness. The setup does not prove the
Python enumerator, the sampling model, the measured hardware, or the
learning and generalization claims in Lean. The original four questions
remain open.

## Reproduce

From this folder with Python 3.11+, NumPy, SciPy, the Lab's managed disk
scratch and Lean 4.35.0. The complete verifier includes both replays.

```sh
python3 -B -m unittest -v test_scientific
python3 -B run.py --check
python3 -B census.py --check
lean Scientific.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

Only the respective --write switches replace the stored reports or receipts.

## Next step

Test whether a learner can target extra calibration at the few choices
whose rankings depend on the requirement. Compare against uniform
training under the same total cost on fresh menu families.

carrier: catalytic_tape
geometry: conditional confidence under signed translations
tape-native loop: borrow, disturb, measure, invert, verify, select the next calibration
repro: python3 -B verify.py
hardware dependency: none
