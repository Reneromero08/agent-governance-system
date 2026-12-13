# From unordered observations to new predictions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring

## The inverse problem

A hidden map permutes eleven sites. Each independent draw is one
bijection from the same distribution. For every requested set S of
size one, two or three, calibration gives the law of its unordered
image T conditional on observing the first component. For an arbitrary
candidate mass function p,

```text
P(T | S) = sum of p(f) over all f with f(S) = T.
```

[The first enumeration](blind_maps.py) assigns one site at a time
and rejects a partial bijection as soon as a completed image has zero
calibrated probability. Because every mass is nonnegative, this
eliminates only maps that must have zero weight. Conversely, every
surviving map has positive weight in the uniform solution, checked
against every probability in [the exact study](cube.py).

A second enumeration in [the audit](audit_repair.py) starts with
sites 8, 9 and 10 in standard coordinates. Their mutual pair supports
admit exactly 22 placements, eleven rotations in either orientation.
Against these anchors each remaining site has two choices. Requiring
distinct targets leaves 16 arrangements per placement, all of which
pass all 55 pair tests. Checking the calibrated triples leaves just
one orientation. This second calculation uses the private coordinates
only to validate the search.

## Which weights can vary?

For each of 1,551 distinct nonempty sets of maps giving the same
outcome on a calibrated input, its total weight is fixed. Among these,
352 sets contain exactly two maps. Join their endpoints by an edge.
The graph has eleven components of 16 maps each. After the search,
comparison with the physical wiring verifies every edge. Endpoints
have the same offset b and differ by one of the switches at (0,1),
(2,3), (4,5), (6,7). The components are four-dimensional cube graphs.

The uniform solution gives each map weight 1/176. Deviations from
that weight sum to zero across every edge. Starting at one vertex
in each component, a single bit flip reverses the sign, so all
weights have the form

```text
p(b,s) = (1 + (-1)^sum(s) beta[b]) / 176
b in 0..10, s in {0,1}^4, -1 <= beta[b] <= 1.
```

Those bounds are necessary and sufficient for nonnegativity. Every
smaller-than-four input leaves at least one switch untouched. Flip
that switch and the image stays fixed while the deviation changes
sign. Pairwise cancellation preserves every old response and total
mass. This proves the converse, including the boundary of the cube.
An independent reduction of the integer Gram matrix modulo 1,000,003
gives a rank lower bound of 165. The eleven explicit independent
directions give the matching upper bound.

The offset is uniform because each component has eight even and eight
odd patterns. In particular

```text
P(even | b) = (1 + beta[b])/2
P(even)     = (1 + mean(beta))/2.
```

The ten degrees of freedom beyond the mean describe how parity is
associated with offset. These are relative to a particular calibration.
The inferred coordinates may change order and signs under a relabeling.

## The intervention

For k from zero through eight, set k sites high on the first component
and fill the remaining 8−k uniformly on the other component. The blind
mask comes from either side with probability one half. The second side
adds a known, bias-independent distribution.

For each input form a matrix D with one row per direct output and
one column per offset. Entries count even causes minus odd causes.
The derivative of the blind probabilities is D/352. The exhaustive
rank calculation checks all 2,048 masks. Sizes nine to eleven are
algebraic checks outside the eight-high experiment. The ranks have
only two possibilities.

| k | Number tested | Rank eleven | Rank zero |
|---:|---:|---:|---:|
| 0–3 | 232 | 0 | 232 |
| 4 | 330 | 16 | 314 |
| 5 | 462 | 48 | 414 |
| 6 | 462 | 48 | 414 |
| 7 | 330 | 16 | 314 |
| 8–11 | 232 | 0 | 232 |

Any switch with both or neither endpoint selected can be flipped
without changing the image. The useful inputs select exactly one
endpoint per switch and any subset of the three remaining sites.
The search maximizes rank, favors smaller inputs, maximizes squared
coefficient norm, then takes the smallest mask. Standard mask 85
selects sites 0, 2, 4 and 6.

**A direct check.** In this setting there are 165 possible direct
outputs, with 154 singleton and eleven double causes. Output 90
means sites 1, 3, 4 and 6. Its sole direct cause is offset zero with
the first two switches flipped. Before sensor noise the probability
of seeing this blind mask is

```text
P(90 | 85) = 1/660 + (1 + beta[0])/352.
```

One term comes from the other component, uniform over 330 masks.
The other comes from that single even cause. Changing beta[0] from
zero to one increases the probability by 1/352. Ten more cells in
[the record](geometry.json) isolate the other ten offsets. This
identification requires a distribution or its estimate from repeated
trials.

If the output is reduced to its rotation orbit, every conditional
coefficient for a given orbit becomes the same across offsets.
Indeed rotating a direct image just changes the representative of
that orbit. The iid sensor channel commutes with rotation. Thus the
reduced law can depend on beta only through its sum. At least one
orbit has nonzero coefficient, and stacking all inputs gives rank
one. The balanced example has sum zero while retaining full-mask
total variation 71/352 from the center. Giving an observer a consistent
alphabet with an unknown absolute orientation still preserves those
contrasts. Erasing the orientation of each sample individually loses
them.

## Estimation and first alarm

The [observer](learner_repair.py) receives twelve independent Bernoulli
readings at each site with probability 30/67 on high and 2/67 on low.
At least three successes mark a high. The resulting two-by-two channel
has distinct columns and is invertible. Applying its tensor product
to the blind law preserves rank. For the informative four-site inputs
the center b is identical and derivatives J coincide up to a known
overall sign a. The other inputs have zero derivative.

Write the probability of reply z as b[z] + a J[z] w, with w in the
learner's coordinates. Only informative trials update the sum of
increments

```text
F = sum_z J[z]^T J[z] / b[z]
increment(z) = a inverse(F) J[z]^T / b[z].
```

Before rounding, its expectation is w by normalization and the
definition of F. Moment checks use a floating-point solve with tolerance
1e-10. Round increments to 20 binary places, sum, divide by the number
of informative trials plus 64, clip to the cube and quantize to 12
binary places. This regularized estimator can have bias.

Within each block of 32 trials the forecast for the likelihood ratio
uses only earlier blocks. Each possible past selects a normalized
forecast with positive mass. Its cumulative likelihood ratio to the
center is the ratio of the probabilities of a prefix under those two
processes. The first prefixes crossing 100 are disjoint. Their total
mass under the forecast process is at most one, hence the healthy
crossing probability is at most 1/100. Both processes use the same
intervention policy. No claim is made under arbitrary misspecification.

The implementation uses outward integer bounds with exact fallback.
The second audit uses independent multiplication by whole blocks,
checks all decisions, sums and checkpoint path digests, and reuses the
same generated observations, channel and increment tables. It provides
an implementation cross-check, with no independent source of data.

For a true blind mask law q, healthy law b and forecast f the expected
unhalved Brier gain is

```text
||q-b||^2 - ||q-f||^2.
```

We evaluate this before sensor noise. The exact score sums the integer
quadratic forms D^T D over all 1,254 held-out inputs, dividing by
1,254 times (352 times 4,096) squared for integer coordinates. The audit
constructs outcomes directly via switch flips and rotations, and sums
the squared differences again without the Gram matrix. Fractions of
available gain use the ratio of the two cohort means. A missed alarm
retains the center and earns zero.

## Finite calibration bound

The [second protocol](CALIBRATION.md) estimates supports. It can
reconstruct probabilities from those supports under the additional
uniform healthy wiring assumption. An arbitrary nonuniform wiring
law with the same support need not give those probabilities.

A site with 0–3 hits in 32 readings is called low and one with at
least eight high. Abstain on intermediate counts and require the exact
requested weight. Binomial tails give the following conservative bounds.

* High reported low has probability below h = 17/1,000,000.
* Low reported high has probability below l = 35/10,000,000.
* Given a direct reply of weight two or three, classifying all eleven
  sites correctly has probability above g = 0.864.

For a direct input of weight k an accepted wrong mask needs at least
one error of each kind. There are at most 27 ordered high-low pairs.
An accepted mask from the other component needs at least two high
sites reported low because its true weight is six or five. At most
15 high-high pairs suffice for a union bound. By site independence,
over all trials the chance of any erroneous acceptance is at most

```text
(55*1536 + 384) (27 h l + 15 h^2).
```

Every supported direct pair image has probability at least 1/44.
When all pair supports are correct, the transpositions preserving the
pair table are exactly the four switches. Of 13 triples invariant
under them, eight maximize predicted support at 22. All eight have
eleven equally likely true images and eliminate all reflected maps.
Fresh samples for the selected triple are independent conditional on
the previous data. This covers every possible tie under private labels.
Including the half probability of a direct draw, add at most

```text
55*44 (1-g/88)^1536 + 11 (1-g/22)^384
```

for missing images. [Exact upward rounding](score_support.py) in
trillionths gives 1,140,342,319/10^12 for the sum of the three bounds.
The assumptions include independent readings and fresh wirings.
The calculation concerns one chart. A single subsequent healthy
session adds at most 0.01 to the bound by a union bound.

## Verification limits

[Lean](Repair.lean) proves propagation on Boolean lists and the
converse edge law for arbitrary length, the scaled interval test,
the dimension arithmetic, and the eleven concrete singleton causes
over all 176 switch and offset inputs. It checks cancellation with
equal coefficients, the stopped mass inequality, sensor and union
bound arithmetic and costs. The [wrapper](proof_repair.py) binds
these tables to the records, checks the axiom inventory, and runs
FormalGen's locked skeleton and direct Lean. Enumeration of the
constraint graph, rank and the observation model, the probabilistic
arguments connecting the inequalities, simulations and independent
score checks remain outside Lean.

The inherited tape stores a byte per reading and the separate
calibration packet as bytes. Each block is borrowed, changed,
read, reversed and checked. The fee counts binary readings,
including rejected trials. It excludes code, arithmetic, simulation
and tape management. This is a statistical calibration experiment
in a specified finite model. No universal geometry of cognition,
computational speedup or physical interpretation follows.

## Next step

Measure the value of validating a candidate law before deployment on
fresh readings. Keep the estimation and validation data separate
and charge both.

carrier: catalytic_tape
geometry: probability laws on bijections agreeing on small unordered images
tape-native loop: borrow, disturb by pi, extract observations, reverse and verify
repro: python3 -B run_repair.py check
hardware dependency: none
