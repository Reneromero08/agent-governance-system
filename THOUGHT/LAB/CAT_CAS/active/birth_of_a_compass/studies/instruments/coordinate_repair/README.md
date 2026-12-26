# Can the Compass diagnose and repair its own failed measurement?

**It repaired all 96 failures from the previous run.** In every case
one interaction between two binary coordinates was missing. Adding
that product, with linear adjustments in 34 cases, recovered the full
measurement. The old Compass then recovered a new switch mask and delay
on **96/96** fresh tasks.

On another 96 devices the same training observations justified exactly
the same repairs. All 96 repairs were wrong. The independent check
stopped every one before deployment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B repair.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## One failure, four observations

In [setup 3](records.jsonl), the Compass examined the old formula's
errors. It grouped the unseen region into a six-bit chart. Holding four
bits fixed, it varied the other two. Every hypothesis built from a
constant and individual bits predicts an even number of flips around
this square.

| Chart bit 2 | Chart bit 5 | Packet | Votes to flip the old reading | Decision |
|---:|---:|---:|---:|---|
| 0 | 0 | 68 | 141/512 | Keep |
| 1 | 0 | 72 | 148/512 | Keep |
| 0 | 1 | 132 | 152/512 | Keep |
| 1 | 1 | 136 | 358/512 | Flip |

The first three corners ruled out a change from either bit alone.
The fourth flipped. Its pilot had already voted 51/64 to flip.
The 358/512 came from a separate confirmation. The rule the learner
constructed inside the missing region was

```text
new reading = old reading XOR (z2 AND z5)
```

Here z denotes the recovered chart coordinates, with indices from
zero. This one product changed 16 packet values. Only one of those
16 was in the fitting set. The new formula got the other 15 right
before verification. Outside the region, it left every prediction
alone. On fresh commands the original search returned mask 6
(switches 1 and 2) and delay 153. It correctly forecast 92 of 128
changes at that delay versus 55 at one tick.

## What was discovered

The [registered design](PROTOCOL.md), committed as `4487a601`,
starts with the 96 rejected stress measurements from
[coordinate invention](../coordinate_invention/README.md). That
experiment hid 64 of 256 possible packets. Every failed formula was
already unique in its fitted family. The old formula missed 16 or
48 entries. The new question concerns the structure of those mistakes.

The [policy](correction.py) receives the familiar support, the frozen
table and a service returning familiar successor packets after a chosen
start. It gets no true labels, degree, previous validation scores, task,
sensor map or condition identity. Orientation is inherited from the
familiar data. These are new samples on previously studied sensors.
Packet identities may recur from the earlier validation. The 42 reserved
positions are untouched by the repair fit and by the original fit.

1. Recover the missing affine plane from the support. Pick its smallest
   member as origin, and add independent displacements in packet order.
   The six binary coordinates give 64 possible inputs.
2. At zero and the six unit points, infer whether the old formula needs
   to flip. A disagreement with the familiar successor votes to flip.
   Require 318 of 512 votes for one side. Those seven decisions fix
   an affine correction.
3. Take 64 fresh votes on each of the 15 two-bit points. Odd parity
   around any square contradicts the affine prediction. If this happens,
   buy 512 fresh votes per two-bit point and keep only confirmed terms.
   Weak full votes cause abstention. The pilot-only comparison keeps
   pilot decisions directly. Pilot ties leave the affine prediction.
4. Combine products algebraically, freeze the repaired table, and
   verify it using 128 new restarts at **each** of the 42 remaining
   packets. Require at least 72 matches at each and 3,584 of 5,376
   overall. No retry or adjustment from the check.

We supplied the Boolean operations, the square test, the maximum
quadratic order of the local correction and conditional restarts.
The learner determined the chart, whether affine predictions failed,
which interactions explained the failures, and a minimal factorization
within that language. The rank certificate concerns the residual on
this plane. It does not establish the physical cause of a sensor error.

## Paired outcomes

Each of 96 starting tables faced six conditions. The three new stable
controls kept the familiar sign map and balanced hidden emissions. The
[simulator](repair_world.py) generated the control corrections separately
from the solver. The four stable results share setups.

| Condition | Nonlinear products proposed | Verified exact | Correct new task |
|---|---:|---:|---:|
| Previous failures | 1 in all 96 | 96/96 | 96/96 |
| Already correct | 0 in all 96 | 96/96 | 96/96 |
| New affine error | 0 in all 96 | 96/96 | 96/96 |
| Two independent interactions | 2 in all 96 | 96/96 | 96/96 |
| Deceptive twin | 1 in all 96 | 0/96, all rejected | Withheld |
| Independent fair successors | No reliable anchors | 0/96, all held | Withheld |

On the 384 stable cases the policy recovered all 16,128 reserved
entries. The previous wide search used the frozen readings with a
different switch mask, delay and command stream. For each setup the
mask changed by XOR 5 and the lag advanced 137 modulo 384. All new
delays exceeded one. No downstream decision changed a repair.

| Fresh change forecasts | One tick | Recovered delay |
|---|---:|---:|
| Previous failures | 6,273/12,288 (51.05%) | 8,909/12,288 (72.50%) |
| All stable devices | 24,837/49,152 (50.53%) | 35,609/49,152 (72.45%) |

Exact recovery of a reading leaves random evolution in the task.
Forecast pairs overlap within devices. The scores describe this panel.

## The deceptive twin

The twin agrees with the original on every allowed fitting input and
shares the exact successor transcripts. Its hidden truth reverses four
packets of each sign among the 42 reserved positions. These corrections
have degree five on the chart. Every policy produced the same proposed
table on each original and twin. For the selective policy, all 96
twins had exactly eight wrong entries. Their weakest verification
point got 22 to 33 matches out of 128. On the originals the weakest
point got 73 to 86.

This gives a concrete limit. Even perfect fitting evidence cannot
distinguish those worlds. Verification accessed positions outside that
evidence. The Compass correctly withheld on the twins. It still lacks
a way to repair them.

## What confirmation cost

| Policy on four stable arms | Correct tasks | Fit samples | Verification samples | Task readings |
|---|---:|---:|---:|---:|
| Retain previous table | 96/384 | 0 | 2,064,384 | 221,704 |
| Fit affine only | 192/384 | 1,376,256 | 2,064,384 | 445,684 |
| Always fit all 22 with full votes | 384/384 | 4,325,376 | 2,064,384 | 901,024 |
| Use pilot decisions directly | 384/384 | 1,744,896 | 2,064,384 | 901,024 |
| Confirm when pilots contradict | 384/384 | 3,219,456 | 2,064,384 | 901,024 |

One fit or verification sample is one restarted pair. Task readings
are individual observations, including proposal challenges. These
columns omit the previous discovery costs. Policies share simulated
panels but are charged separately. Selective confirmation saved 25.6%
of fit samples over always fitting all 22 with full votes in this mix.
On the original failures alone it always paid for confirmation and cost
960 more samples per device. **Pilot-only tied the best task score
using 45.8% fewer fit samples than selective confirmation.**

A follow-up calculation in [the independent audit](audit.json) puts
that tie in context. Conditional on correct anchor decisions, the
probability that a successor votes correctly is
`(1 + (23/25)^8 * 7/8)/2`, about 72.45%. Each pair includes eight
independent drift opportunities and a lane change with probability
1/16. Relative to the affine fit, 816 pilot positions required a flip
and 4,944 required none. The exact binomial tails for 64 votes give
about **74.4%** probability that all 5,760 pilot decisions are right
under independent restarts. This estimates pilot fitting reliability
only. It excludes the later verification and task stages.

## Why the product count is minimal

For a correction f, compare the row of four-point differences for
each chart displacement u across every v.

```text
D(u,v) = f(0) XOR f(u) XOR f(v) XOR f(u XOR v)
```

All affine terms cancel. For a single product of linear forms A and B,
the remaining value is A(u)B(v) XOR B(u)A(v). As u varies, its row
can only be zero, A, B, or A XOR B. A sum of m such products therefore
has at most 4^m distinct rows. The audit found four rows on the original
corrections and sixteen on the two-product controls. One and two
products respectively are necessary.

The constructor selects a nonzero entry of the alternating matrix on
the six axes, uses its two incident rows as linear factors, and cancels
that pair of rows and columns. Squares reduce to linear terms. It repeats
until the matrix vanishes. Explicit formulas matched every stable truth
at all 64 points, meeting the lower bound. The [tests](test_repair.py)
also check all 32,768 patterns of pairwise coefficients, including cases
requiring three products.

## What the independent check guarantees

A second **post-run** enumeration in [audit_repair.py](audit_repair.py)
found the distance of the allowed family on the 42 reserved points.
There are 22 binary coefficients and 4,194,303 nonzero differences.
All differ on at least **five** reserved points. Exactly 21 attain
five. One example is `(1 XOR z0) AND (1 XOR z1)`, which is nonzero on
reserved indices 28, 44, 52, 56 and 60.

For any fixed wrong correction when truth is in the allowed family,
each wrong point matches a fresh successor with probability at most
3/10 under the simulator assumptions. For a match multiply by 5/3,
and for a miss by 5/7. The expected multiplier is at most one.
A point passing 72 of 128 has multiplier product at least 2^25.
Thus its pass probability is at most 2^-25. With independent fresh
samples across points, the probability of passing on all five is at
most **2^-125** per frozen wrong proposal. This is a conditional
model bound. A failure outside the family may be confined to fitting
positions and need never appear on the reserved set.

## Reproduction and scope

The [measurement](results.json) pins sources and the [journal](records.jsonl).
The evaluator checked 24,576 phase rows, 17,741,728 tape readings,
2,209,641 temporary toggles and 9,607,072 borrowed packet bytes.
Every loan was restored. An initial summary counted forecasts three
times while looping over reporting groups. The corrected replay preserved
the per-device journal byte for byte. A test checks each denominator.

[Lean](Repair.lean) checks 14 results on parity, the product bound, twin
ambiguity and probability arithmetic. The exhaustive distance census
and Python execution are separate checks. The probability argument
requires the supplied noise law and independent restarts. The
[verifier](verify.py) replays the run and audit and checks the FormalGen
chain from [diagnosis](evidence_diagnosis.json) to
[minimality](evidence_minimum.json).

Run here with managed disk scratch, Python 3.14.4, NumPy 2.3.5, Lean
4.35.0 on PATH and Lab FormalGen.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_repair
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

Use `python3 -B repair.py --check` for measurement alone and
`python3 -B audit_repair.py` for enumeration. The default replay
requires byte equality with the saved evidence.

## Next step

Can a failed prediction guide a change to the language of the model?
Give the Compass a new discovery budget on the deceptive twins. Let it
choose a failed region to investigate and infer the required interaction
order. Hold back fresh tests that never enter revision. Include a control
with no persistent error pattern and compare against always increasing
the order. Charge for every comparison.

carrier: catalytic_tape
geometry: four-point parity, alternating forms and distance on held-out packets
tape-native loop: borrow, toggle, compare, uncompute, restore, verify and forecast
repro: python3 -B verify.py
hardware dependency: none
