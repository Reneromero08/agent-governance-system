# Calibration, transfer and deployment

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

## A common unit for decisions

The [parent model](../repair_geometry/METHOD.md) has eleven sites
and four disjoint switches followed by a uniform rotation. The reader
knows that the hidden map is a bijection. From exact or measured
small-set responses it discovers an eleven-dimensional family of
laws. In physical coordinates the probability of offset b and switch
pattern s is

```text
(1 + (-1)^sum(s) theta[b]) / 176.
```

Each component of theta lies in the unit interval with either sign.
The reader's coordinates can differ by any permutation and sign flips.
One repeated probe, identified from the calibration, supplies thresholded
sensor words with law (a + J theta)/D. Each trial costs 132 binary
readings. The validation experiment starts with the parent's noisy
first alarm. The later transfer experiments start directly with a
known family of balanced changes and a fixed measurement budget.
They are different tasks.

For an unseen intervention S, let M be the integer matrix whose row
for a particular output sums the signed causes of that response. The
blind law differs from the healthy forecast by M theta / 352. The
other component contributes a constant. Sum M-transpose M over the
1,254 applications to obtain G. This matrix can be computed from
the recovered wiring family without seeing **any** target outcome.

For integer estimate w, quantization Q = 4096 and scale t, the gain is

```text
B = w' G w
V = G w
gain(t) = t (2Q theta' V - t B) / (1254 (352 Q)^2).
```

This follows by subtracting squared distances on every output. The
score averages gains over independent charts or events as specified
in each protocol. Recovery divides average gain by average gain with
the exact law. Truth, estimates and fractions of steps are priced
on a common integer grid. Outcomes are integrated analytically, so no
test-set draw can select the forecast. All decision costs count
sensor trials, excluding computation.

## Fresh evidence for a frozen proposal

Hold the alarm estimate fixed. A proposed positive step is unhelpful
on the half-space 2Q theta' V ≤ t B. Under the old design, a known
integer response table and the parent's inverse-information increment
I(z) give a noisy measurement of that scalar. Write S = 2^20 for the
increment scale and Y(z) = 2Q I(z)' V. For either sign d in {+1,−1}
the excess expectation over d 2Q S theta' V is bounded above by

```text
c(d) = ceil((d a'Y + norm1(J'Y - 2Q S D V))/D).
```

This follows because a linear functional on the whole cube attains
its maximum by choosing each coordinate's sign independently. Computing
the bound using the actual rounded increments avoids assuming that the
floating-point fit is exact. [The test](validate_law.py) multiplies
the successive factors

```text
1 + (d (Y(z) - t S B) - c(d)) / R.
```

The [protocol](PROTOCOL.md) fixes the positive integer R before the
new observations. Each factor lies in [1/2, 3/2]. The expectation is
at most one under the null of no benefit for d positive, or no harm
for d negative. Starting at one, the total evidence weighted by the
true probabilities of the first crossing prefixes cannot exceed one.
Indeed, children of each still-active prefix divide at most the
parent's mass among themselves. A crossing takes at least twenty
times its probability mass, so the chance of a false crossing at
any checked block is at most 1/20.

All positive tests have identical denominators and corrections.
Products are nonincreasing in step size for each fixed history.
Conditional on the past and the fixed future law, the smallest
unhelpful positive step, if any, is fixed. A mistaken deployment
anywhere on the grid implies that this particular test crossed. Thus
the **same 5% bound** covers all four steps and all checks in one
session. The diagnostic for rejecting a full change has its own
5% bound. These probabilities concern a session with correct calibration,
not a batch or the probability of harm conditional on deployment.
The parent's calibration bound adds at most 0.1141 percentage points
per paid chart under its independent noise assumptions. No such
guarantee is intended for a changing law during validation.

Using all rotations of a balanced future as the stress test gives
another exact conclusion. Without orientation, every rotation gives
the same observation law. Conditional on any forecast obtained this
way, the average future vector over the uniformly weighted rotations
is zero. The cross term in the gain therefore vanishes. The remaining
term is nonpositive, with the center attaining zero. This holds even
when the old law and clock order are given. The 11 branches of one
chart are correlated through the shared random innovations.

## Derive the transferable alphabet

In physical order, the first row of G is

```text
1792  16  -256  32  128  -64  -64  128  32  -256  16
```

Every next row is a rotation. In any learned frame the two strongest
off-diagonal magnitudes in each row remain 256. They connect physical
sites two steps apart. Since 2 generates the cycle of length 11,
those edges describe a single cycle. [The learner](phase_code.py)
walks it, choosing a sign at each new site so the edge becomes
negative. The closing edge also agrees. Every symmetry of this
metric among signed permutations must preserve the cycle. A cycle
map is determined by a starting site and one of two directions.
Preserving edge signs then fixes every sign after choosing the first.
This gives an upper bound of 11 × 2 × 2 = 44.

Every one of these actions is possible without changing calibration.
Rotate the output names for a translation. Reflect both alphabets by
i ↦ 7−i modulo 11 to reverse the order. That reflection permutes the
four switch pairs and the three unswitched sites. Exchange the two
input names at one switch to negate the parity bias everywhere.
[The physical audit](audit_clock.py) enumerates all 44 composites on
all 176 bijections. Each action permutes the full support, hence
preserves its uniform healthy law. This matches the upper bound
within signed coordinate changes. It makes no assertion about all
symmetries of an arbitrary representation.

On the balanced alphabet put the unique zero at the origin. Choose
the five positive entries among ten, giving 252 anchored words.
Reversal and negation act on these. Negation has no fixed word.
Reversal alone cannot fix an odd number of positives on mirrored
pairs. Reversal followed by negation fixes 32 words, with free
choice on one side of each pair. Thus there are 32/2 = 16 classes
of size 22 after restoring rotations and 220/4 = 55 classes of size
44. The [certificate](Validation.lean) also enumerates anchored
representatives directly. Six bits cannot distinguish all 71
classes in a fixed-length zero-error code. Seven can, assuming
the common vocabulary. This is no lower bound for approximate
prediction or for a different alphabet.

Every class includes both a vector and its negative. Its conditional
mean under the uniform word prior is zero. Given a local likelihood,
the posterior generally breaks that tie. A reader can have the same
mean prediction after learning a class and a different forecast as
soon as it sees the next observation. That is the operational link
between sharing a symmetry class and generating new predictions.

## Reading a packet

Each calibration determines the local cycle and sign convention.
The source sums relative likelihoods over each orbit under a uniform
prior over **words**. This weights classes of different sizes correctly.
The winning index in lexicographic representative order is the only
payload. Both fields of the hidden pairing, the actual alignment and
the latent vector, remain in the generator and scorer.

Each recipient evaluates log likelihoods of all 2,772 words. Full
trust restricts the posterior to the named orbit. A half-weight mixture
uses the prior that is uniform over all words with probability one
half and uniform within that orbit otherwise. The resulting mean,
rounded to 12 binary places, is the local forecast. All sender and
receiver data are drawn independently given their related laws.
No source word, trajectory, estimator state or shared coordinate match
is passed. A zero-based class number in the journal denotes a possible
seven-bit message. Journal serialization and simulated transmissions
do not constitute a hardware bandwidth measurement.

## Three distinct fleet cohorts

The paid fleet uses the parent uniform healthy prior over compatible
wirings. All 32 devices recovered the correct supports from 55 pairs
and one adaptive triple. Reuse the same measured calibrations across
events. The event shapes and observation streams are new. Conditional
on this fleet every event draws one balanced word, then independent
rotations, reversals and sign changes for the other readers.

* **0–255** compare equal allocation, concentrated training and
  shared shape. The 8-, 16- and 32-member teams use nested prefixes.
* **256–511** compare a fixed posterior tolerance to local and shared
  controls. The assumed prior places 3/4 on the announced class and
  1/4 on the entire alphabet. For a step t, sum posterior mass on
  the half-space of no benefit and choose the largest eighth with
  mass at most 1/40. There is no universal 2.5% error bound.
* **512–767** test a step schedule fit exclusively on the 0–255
  archive. That schedule uses the half-weight mixture. It gets no
  new ground truth, confidence labels or calibrated posterior
  reliability. The cost of historical supervision is separate.

The 32-reader designs compare 288 + 31 × 32 = 1,280 trials with
32 × 40 = 1,280. At 132 readings per trial, each arm costs 168,960
bits per event after the common 955,908,096-bit setup. The historical
archive includes deliberately longer control prefixes. It cost
77,822,976 sensor bits across 256 events. The union of prefixes
required to fit the schedule and its risk target would cost 51,634,176
bits. Physical access to the simulated outcome probabilities would
have an additional unknown cost. No amortized field advantage is
claimed. One broadcast per event adds seven bits, or 217 if unicast.
A bonus-trial comparison pays 4,224 additional sensor bits per
32-reader event.

The fitted rule bins w' G w, proportional to squared distance from the
center of the future predictions. For each of eight bins with 992
examples, count gains and harmful changes on the grid 0–16 sixteenths.
[Dynamic programming](fit_policy.py) keeps the best cumulative gain
at each exact harm count and last step. It requires nondecreasing
steps across bins. Training permits at most 182 harms, four fifths
of the baseline count rounded down. The learned numerators are
10, 10, 11, 12, 13, 13, 15, 16. The single fitted fraction is 11/16.
[The independent check](score_policy.py) enumerates all 735,471
nondecreasing schedules, including the 17 constants. It checks
the same objective and both tie breaks. On the third cohort the
sender identified 215 of 256 classes correctly. Neither schedule
abstained. The entire learned schedule and bin boundaries are
assumed shared prior to deployment.

Paired differences use event means. Reported standard errors are
sample standard deviations of those differences divided by the
square root of the number of events. Reader errors can be correlated
within each event. Stale messages use the next event's packet with
cyclic wraparound, so those comparisons have an extra dependence
across events. Treat their standard errors descriptively. Recovery
is a ratio of aggregate gains. Win counts compare per-event gains.
Percentage-point differences can therefore have a different order
than win counts.

## Verification scope

The registrations and forecasts are ordered by these commits.

| Study | Plan | Predictions |
|---|---|---|
| Validation | `f1a8028d` | `9f437d8d` |
| Transfer | `27c4e1b7` | `87392713` |
| Teams | `b838324e` | `548c6f3e` |
| Posterior guard | `839e006c` | `7cb61566` |
| Supervised follow-up | `2601dbbc` | `1c86d4e5` for the fit and `e46a0a88` for deployment |

The study uses transparent synthetic seeds and a reproducible Git
sequence. There was no external blinding authority. A borrowed byte
encodes each sensor bit using the parent's XOR tape, with restoration
checks. Sensor fees count only the stated observations. The additional
simulator runs and audits are excluded from decision costs.

[The independent channel](audit_clock.py) computes the probability
of each of the 2,048 thresholded words directly by counting overlap
with true high sites. It uses full physical order. The 507-group
implementation uses the inferred order. [The wager audit](audit_validation.py)
checks 10,700 first crossings or noncrossings using exact products per
block. [The first transfer audit](audit_transfer.py) separately checks
528 messages and 80,032 rounded forecasts. [The guard scorer](score_guard.py)
reconstructs 24,064 posterior decisions, and [the deployment scorer](score_policy.py)
checks all test messages, predictions and bin choices. These checks
reuse the random-data generator. Separate source code and physical
coordinates check the decoder. The results are one set of simulations.

[Lean and FormalGen](proofs.json) check the scalar gain identity,
support bound, ordering of steps and products, an abstract mass
bound on finite evidence trees, cancellation, the strongest entries
in the Gram row, enumeration of anchored classes, and budget and
outcome arithmetic for the first fleet. The construction of that
tree from probability laws, graph recognition, search, calibration,
subsequent guard and fitted-policy results are outside Lean. The
proofs use standard Lean axioms documented in the receipt. No
theorem asserts that team sharing generally helps.

## Next step

Replace supervised gain labels with estimates from paid holdout
responses. Keep the next fleet unseen during fitting and charge
for the data used to learn the policy.

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_validation.py check
hardware dependency: none
