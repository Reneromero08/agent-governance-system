# Can the Compass invent a measurement when the old ones fail?

**Yes, within this finite family of sensors.** We removed the sign that the
[previous Compass](../autonomous_expansion/README.md) used. It received
eight anonymous bits per tick. No single bit, pair or triple carried
information about the sign. By watching packets in sequence and choosing
new comparisons, it learned a Boolean formula that recovered the sign up
to a global flip on **190 of 192** devices. It withheld on two.

The old Compass took that new one-bit reading unchanged. It recovered the
hidden switches and delay on all 190 deployments. None of 1,536 trials with
individual bits produced a decision. A separate check rejected all 96
devices where the fitted formulas were too simple.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B invent.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## One measurement you can inspect

Setup 3 had two devices that agreed on every training observation. The
Compass found two formulas consistent with both. They disagreed on the
same 64 packet values that training had never shown. It chose packet
**68**, then asked for 256 fresh successors starting at that packet.

| Device | Successors in class 0 | Successors in class 1 | Inferred class of 68 |
|---|---:|---:|---:|
| Base | 186 | 70 | 0 |
| Twin | 71 | 185 | 1 |

The base formula below uses bit 0 for the least significant tap.

```text
sign = x0 XOR x1 XOR x3 XOR x4 XOR x5 XOR (x3 AND x7) XOR (x6 AND x7)
```

One decision about 68 selected between two complete formulas. That fixed
the other **63** unseen packet values on each device before validation.
A fresh check gave 1,456 and 1,484 matches out of 2,048. Both instruments
then recovered switches 0 and 1 and a **16-tick delay**. The formula has
an arbitrary polarity. Flipping every output preserves all sign changes.

## What the learner could observe

The [protocol](PROTOCOL.md) was committed as `e25cdf16` before fitting.
Each of 96 setups uses a new sensor map, a shared familiar sample, two
regular devices and a separate stress test. Counts of devices describe
paired results. The benchmark supplies a six-handle setup procedure,
a persistent sign during calibration, the Boolean operations, a minimum
degree rule and the ability to restart at selected packets. The learner
gets no sign labels, true degree, tap roles or hidden-region map.

* **Masking.** The evaluator uses four parity shares and four context
  bits. A context-dependent polynomial changes the parity. Tap order,
  polarity and the context coordinates are scrambled. Two context
  conditions hold back 64 of 256 possible packets. For any selection
  of up to three taps, flipping a missing share pairs each emission with
  one of opposite sign at the same context. Equal multiplicities held
  in all 52,992 projection checks across both regions and all devices.
  The joint packet still contains the information.
* **Discovery.** The [learner](synthesis.py) groups packets by the sign
  of the leading eigenvector of centered, symmetrized transition counts.
  There are 16,384 independent two-tick blocks with switches off, plus
  512 separate check pairs. At 2,048 blocks all 96 splits passed the
  coarse prediction check but **zero** were exact. At full budget all
  96 matched the familiar partition exactly. Shuffling successors gave
  zero passes. No linear formula fit the exact cuts.
* **Ambiguity.** The learner adds products by degree and keeps every
  compatible formula at the first successful degree. Each pair of
  regular devices disagrees everywhere on the hidden region. For any
  common prediction in the same orientation, exactly one device is
  right at each hidden packet. Without new evidence, paired accuracy
  is therefore **6,144/12,288**, even with perfect familiar recovery.
* **Purchase.** Choose the lowest packet on which the formulas disagree.
  Each answer splits the family equally. The [apparatus](device.py)
  supplies 256 familiar successors on independent restarts for that
  packet. The learner requires at least 165 votes for one class.
  The 767 regular purchases cost **196,352** successor samples. Setup 91
  twin got 158 votes at its seventh purchase. Setup 92 base got 163
  at its sixth. Both stopped there.

## The geometry of the remaining questions

In hidden coordinates let x and y be the two bits defining the unseen
plane H where both are 1. The other six bits are z. In Boolean arithmetic,
the difference of any two candidate formulas is

```text
A(z) XOR x B(z) XOR y C(z) XOR xy D(z).
```

Agreement on the three visible choices of (x,y) forces A, B and C to
vanish. Only xy D(z) remains. The hidden coordinate change is invertible
and affine, so the degree bounds survive. Conversely every D of the
allowed degree gives a completion by adding this difference to a fit.

| First degree that fits | Setups | Coefficients | Rank | Free bits | Formulas | D on H |
|---|---:|---:|---:|---:|---:|---|
| Two | 48 | 37 | 36 | 1 | 2 | Constant |
| Three | 48 | 93 | 86 | 7 | 128 | Affine in six bits |

For the 128 possibilities, six binary decisions give at most 64 leaves.
Seven independent answers suffice. The origin and six unit vectors are
one choice. Setup 8 selected public packets 0, 2, 4, 24, 32, 72 and 128.
The lower bound concerns the full minimum-degree family and binary
answers. Extra knowledge about how the generator constructs its two
twins could narrow the family.

The original rank comparison used the **95** setups with a complete
base purchase list. All 95 lists had full rank. Random lists did too
in 6,144/6,144 quadratic and 2,473/6,016 cubic trials. A separate
[enumeration](census.py) reconstructed the planned questions for all
96 setups from the familiar data and candidate formulas. This includes
the unasked seventh question in setup 92, without imputing an answer.
All 96 plans distinguish all candidates. Across all 384 ways to drop
one question, each possible remaining transcript fits exactly two
formulas.

On the full 48 cubic plans, **48/48** chosen sets distinguish all
128 formulas versus **2,527/6,144** random sets (41.13%). The first
random point sets the origin. After i independent differences, the
affine span has 2^i points. The probability for seven distinct random
points to succeed is the product of (64 - 2^i)/(63 - i) for i from
0 through 5, or **43,008/104,371** (41.21%). This compares question
locations under correct answers. Vote noise still matters.

## Two ways to see the same 128 possibilities

This follow-up came **after** the registered run. Write the answers
at the seven chosen packets as a bit string. Every string occurs once,
so those labels form a seven-dimensional Boolean cube. Compare the same
formulas by their predictions across all 64 hidden packets and the
distances change.

Any two distinct candidates differ by a nonzero affine function on H.
A constant difference reverses all 64 signs. A nonconstant affine
difference reverses exactly 32, since flipping a bit with nonzero slope
pairs each zero with a one. As vectors of signs, two such predictions
have inner product 64 minus twice the number of disagreements. Each
vector has one opposite and 126 perpendicular neighbors. After scaling
to unit length the 128 vectors are the vertices of a **64-dimensional
cross-polytope**. This is the geometry of candidate predictions under
uniform weighting of these packets. It depends on the model and metric.

The census counted 387,072 perpendicular pairs and 3,072 opposite pairs
within the 48 cubic setups. The [tests](test_invent.py) independently
multiply the signed prediction matrices. They also follow the actual
purchases. Once k independent answers fix an affine function on k
points, they determine it on the entire affine span of size 2^(k-1).

| Accepted answers | Formulas left | Hidden packets fixed | Regular devices reaching this point | Stress devices with a wrong fixed value |
|---:|---:|---:|---:|---:|
| 0 | 128 | 0 | 96 | 0/48 |
| 1 | 64 | 1 | 96 | 0/48 |
| 2 | 32 | 2 | 96 | 0/48 |
| 3 | 16 | 4 | 96 | 4/48 |
| 4 | 8 | 8 | 96 | 7/48 |
| 5 | 4 | 16 | 96 | 12/48 |
| 6 | 2 | 32 | 95 | 26/48 |
| 7 | 1 | 64 | 94 | 48/48 |

Every value fixed at each recorded stage was correct on regular cubic
devices. On the stress devices, the family shrank just as cleanly while
its predictions became wrong. **A unique answer can coexist with a
false assumption.**

## Validation and transfer

The learner froze each formula before checking 2,048 fresh pairs that
start on hidden packets excluded from purchases. A noisy successor from
the familiar set is the second packet. A two-thirds agreement threshold
allowed deployment. The evaluator separately compared the entire frozen
table against truth up to the familiar orientation.

| Check | Result |
|---|---:|
| Exact full tables on regular devices | 190/192 |
| Correct hidden entries excluding purchased packets on those 190 | 11,406/11,406 |
| Predicted equality on fresh noisy pairs | 281,745/389,120 (72.41%) |
| Independent fair control | 195,190/389,120 (50.16%), 0/190 passed |
| Degree-four interventions | 0/96 passed |

The stress rule reverses 16 hidden entries. It agrees with both other
devices on every familiar packet. Each completed fit missed either 16
entries (87 cases) or 48 (nine cases). The fresh check stopped all 96.
It identified a failed prediction. It supplied no repair or diagnosis.

[Transfer](transfer.py) uses a new command stream and the existing wide
search over 384 delays and eight switch subsets. The 96 setup delays
range from 1 to 383. Each policy pays for its own independent challenges.
A call requires both the exact switch subset and delay to score as right.

| Input to the same search | Right | Wrong | Held |
|---|---:|---:|---:|
| One original tap, eight trials per device | 0 | 0 | 1,536 |
| Set all free coefficients to zero | 60 | 0 | 132 |
| Learned and independently checked formula | 190 | 0 | 2 |
| Evaluator sign before encoding | 192 | 0 | 0 |

The 60 successes without purchases were precisely the 60 devices
where the default happened to get the entire hidden table right.
The learned policy spent 437,950 discovery and challenge readings
(1,094,805 units, one per reading plus one per toggle). This excludes
setup, fitting, purchases, validation and forecasting. The run makes
no claim of a total cost advantage.

Across the 188 deployed devices with delay above one tick, forecasts
of task changes on a separate stream improved from 12,044/24,064
(50.05%) at one tick to **17,430/24,064 (72.43%)** at the chosen delay.
Measured changes and underlying task changes had the same score on
each device. The forecast pairs overlap within devices.

## Reproduction and proof boundary

[Results](results.json) pin the sources, protocol and [journal](records.jsonl).
The evaluator checked 24,576 phase rows, 6,911,590 tape readings,
1,103,119 temporary toggles and 6,616,934 borrowed packet bytes.
Every loan was restored. The [census](census.json) reconstructs 6,240
candidate tables from recorded coefficients by scalar evaluation,
separately from the learner's transform.

[Lean](Coordinate.lean) checks 12 finite results including the missing
share pairing, global sign cancellation, twin score, polynomial slice,
affine recovery, pair distances, binary tree capacity and threshold
arithmetic. Under independent fair validation outcomes, the likelihood
ratio in the proof has mean one and exceeds or equals 2^160 at a pass.
The trust assumptions about the simulator, statistical independence
and the Python implementation remain outside the theorem statements.
The [verifier](verify.py) replays the measurement and census, checks
the Lean dependencies, and validates the FormalGen chain from
[masking](evidence_blind.json) to [completion](evidence_complete.json).

Run in this directory with managed disk scratch, Python 3.14.4,
NumPy 2.3.5, Lean 4.35.0 on PATH and Lab FormalGen.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_invent
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

For measurement alone use `python3 -B invent.py --check`. For the
independent enumeration use `python3 -B census.py`. The strict verifier
requires byte equality with the recorded outputs.

## Next step

Can the Compass diagnose why a unique formula failed and repair it?
Reserve a fresh budget for testing four hidden packets forming an affine
parallelogram. Compare the observed residual parity against what every
affine correction predicts. Allow a richer family only on independent
evidence of failure. Compare against always widening and always stopping,
then validate on untouched packets and a fresh downstream task. Keep a
sealed control where no repair is possible.

carrier: catalytic_tape
geometry: affine completions, binary answer coordinates and signed prediction vectors
tape-native loop: borrow, toggle, encode, uncompute, restore, verify and forecast
repro: python3 -B verify.py
hardware dependency: none
