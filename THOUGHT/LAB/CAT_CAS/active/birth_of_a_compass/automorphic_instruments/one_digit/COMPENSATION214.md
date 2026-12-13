# A good answer can require a bad last weight

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prefix214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**If I grade only the output, I can reward an error.** The
[214–216 test](BAND214.md) found 12 successful fitted products
at 163. All 12 used a last weight that missed .03. But 28 of
33 estimates missed .03 in the first place. Counting coincidences
cannot tell us which errors mattered.

## Change exactly one weight

I froze every earlier fitted weight and recomputed the product
with each of the three numerical estimates for 163. The observable
has seven components. One component above or equal to 10 ppm
on either mesh is enough to fail. In each band eleven out of
twelve successes survived. No previously failed product passed
all three substitutions. The [registered intervention](LAST214.md)
followed the original scores. It reuses the already studied
[212–214 panel](PLACEMENT212.md) as a retrospective comparison.

| Band and packet | Fitted weight | Reference near | Fitted error in ppm | Error after substitution in ppm | Lower bound across the .03 interval in ppm |
|---|---:|---:|---:|---:|---:|
| 212–214, packet 32 | 0.012060 | −0.258177 | 9.6117 | 10.5544 | 10.4318 |
| 214–216, packet 33 | 1.033032 | 1.202393 | 9.8105 | 10.3542 | 10.2494 |

The last column rounds down. It covers the interval from the
smallest of the three reference estimates minus .03 to the
largest plus .03. Each interval contains every value that
would satisfy the .03 weight test. For these two packets, with
earlier weights fixed, **no value in that entire interval can
pass the gas test at 163**. This rules out an accident of
which reference mesh we chose.

There were two mixed intervals elsewhere, on 212 packet 28
and 214 packet 19. Each includes definite successes and
definite failures, with one boundary subinterval unresolved
after 14 bisections. The [records](t214_last.json) preserve
both. The supplemental packet 24 failed before and after
substitution and adds nothing to the number of reversals.

## Let the earlier weights vary too

On 214 packet 33, the fit with cutoff 163 was the **only**
passing choice. Its worst error came at $s=2.5+20i$. The
next best candidate, 127, missed at 11.0594 ppm.
The [second intervention](PREFIX214.md) tried every cutoff
with each coefficient ranging independently across its
comparison estimates. This amounts to granting the observer
more accurate information and asking whether the same family
of products can use it.

| Allowed coefficients and targets | Smallest lower bound across all ten products on packet 33, ppm | Original 33 packets with some pass / all excluded / open |
|---|---:|---:|
| Each coefficient spans its reference values | 10.3389 | 14 / 19 / 0 |
| Also widen the last weight at 163 by .03 | 10.2341 | 14 / 19 / 0 |
| Also include the earlier fitted values at every prime | 10.2293 | 14 / 19 / 0 |
| Separate stress test with the earlier 212 padding | 10.1008 | 13 / 18 / 2 |

In the last row each coefficient interval has an extra half
millionth on either side. Each component of the reference
target spans both meshes plus a tenth of a millionth on each
side. The two unresolved packets are 8 and 21. Even this
test excludes the entire menu on packet 33. The original
abstention remains a miss. [Complete results](t214_prefix.json)
also include the separate continuation.

These interval calculations are conditional on numerical
reference values. They show compensation for a truncation or
other residual in this model. They cannot identify its full
origin. They do not prove that a particular omitted prime
caused it, that the fit intentionally adjusted the last
weight, or that bias generally helps. More factors can change
the conclusion. Packet 32 on the earlier band already had a
passing reference product at 157.

## What the geometry buys

There are three different questions.

1. Does the fitted weight belong to the accepted parameter interval?
2. Does a product constructed from it enter the accepted region of readings?
3. Can **any** acceptable weight produce an acceptable reading with the other inputs fixed?

Packet 33 answers no, yes, no at 163. The third answer is
the important one. It comes from testing a whole set of
counterfactuals. A small error on a wave observable cannot
validate the particular hidden coefficients used to produce it.

For a product point $p$, target $T$ and tolerance $0<t<1$,
the acceptance region in the target plane is the open disk

$$
|(1-t^2)T-p| < t|p|.
$$

A second disk can encode uncertainty about the target. The
[site test](DISC214.md) checks containment or disjointness
without reading $T$. In contrast, the intervention above
varies the coefficient with the target fixed or enclosed. These
two operations answer different questions about the same fit.

There is a sharp rule for a **single** reading. If
$|T-w|\le b|w|$ for a known $w\ne0$ and $0\le b<1$,
the estimate $(1-b^2)w$ has worst relative error exactly
$b$. Expanding squared norms gives the upper bound. Divide
by $w$ and consider the two admissible targets $1-b$ and
$1+b$. No complex estimate can beat $b$ on both. This is a
minimax statement for the disk model. It says nothing about
whether the physical model fills the disk. The [Lean proofs](FoldBudget.lean)
check these identities and the obstruction on rational pairs.
The same algebra works over the reals. No shrinkage was
applied to the original forecasts.

For a new observer, score both parameter recovery and the
task. When they disagree, test whether an acceptable parameter
can still solve the task before interpreting a successful
prediction as evidence of understanding.

## A rule that changes what we choose

Consider a second score. A product must pass the gas test **and**
every hidden weight used in that product must pass at .03.
Start with the cutoff that minimizes the largest discrepancy
against the wave. If a shorter prefix is guaranteed to pass
for every target in the uncertainty disks, take the shortest
such prefix. Otherwise keep the proposed cutoff.

The [rule](prefer214.py) only needs the proposal and the set
of certified lengths. For any world in the disks, a switch
preserves gas success. Every required weight in the shorter
prefix was already required in the longer one. Consequently
a joint pass cannot become a miss. This [conditional result](SafePrefix.lean)
holds for any nested family of requirements, regardless of
how the unseen weights are distributed. It does not guarantee
a smaller gas error or validity of an assumed disk. A refit
that changes earlier coefficients can invalidate the argument.

| Retrospective replay | Gas passes before and after | Joint passes before | Joint passes after | Available joint passes |
|---|---:|---:|---:|---:|
| 212–214, 35 forecasts, uniform radius | 16 | 10 | 14 | 14 |
| 214–216, 33 forecasts, uniform radius | 15 | 10 | 12 | 13 |
| 214–216, same forecasts, site radii | 15 | 10 | 13 | 13 |

The [replay](t214_prefer.json) uses the earlier dense guide
on 212–214 and the new primary guide on 214–216. Both uniform
controls use a quarter ppm relative to the target. The same
33 forecasts appear in both new rows. The missing packet
remains a failure. Its supplemental output has no passing
product either.

On the new band packets 4, 10 and 25 improved by stopping
at 149, 113 and 151 instead of 163. Only the site-specific
test certified 113 on packet 10. On the earlier panel the
rule moved packet 32 to 157, removing its dependence on the
incorrect last weight. The rule cannot rescue packet 33
because no shorter product passes. This is an analysis of
already scored data. A [new panel](TRANSFER216.md) must test
whether the radii and the improvement transfer.

carrier: catalytic_tape
geometry: separate uncertainty in the hidden parameter and in the predicted observable
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh prefix214.py --check
hardware dependency: none
