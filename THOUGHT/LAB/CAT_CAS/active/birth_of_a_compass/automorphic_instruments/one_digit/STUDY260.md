# What can the Compass know about complex zeros?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour

The Compass counted **417 zeros in 76 rectangles** from real
log-magnitude readings. The independent count agreed on every
packet. Yet two allowed waves can give exactly the same integer
readings and have **five and six zeros** in that same rectangle.
The difference between these results is the distance of the
wave values from zero along the boundary. We can now price
that distance to within five bits of worst-case depth under
a specific observation model.

[Proof of the contour tests](CONTOUR260.md) ·
[Precision as a function of clearance](MARGIN260.md) ·
[Previous study](STUDY259.md) · [Frozen plan](PLAN260.md)

![Six zeros on level 12 and the local margin](CONTOUR260.png)

## What the instrument saw

The archive contains the same 76 numerical odd Picard lifts.
The instrument received one anonymized column of 10,240
perturbed log magnitudes per wave, at $s=7+.87ij$ for
$j=0,\ldots,10239$. It knew the frequency model, the sensor
grid and the error budget. It had no phase readings, level
identities, clean tape, prime labels, reference coefficients,
zero locations or answer-dependent choice of branch.

The task was to count the zeros with multiplicity inside
$[.5,6]+i[.435,12.615]$. The complex variable here is the
argument of the finite wave. The eigenlevels themselves never
changed. A second task allowed the observer to choose a small
disk inside the rectangle containing exactly one zero. The
estimator used the fixed radius-68, order-64 signed Gaussian
model. The .03 weight task from previous studies remains
unchanged. This test graded integer counts.

Imagine walking the boundary in the complex input plane and
watching the **value** of the wave trace a second closed path.
Each net counterclockwise turn of the value around zero counts
a zero inside. The Compass has to show that its entire error
region avoids zero all along that walk. A polygon through only
the four corner values got all 76 answers wrong.

## What was frozen and what changed

| Stage | Commit with predictions | Rectangle releases | Incorrect | Abstentions |
|---|---|---:|---:|---:|
| Initial [charge](posterior260.json) and [reader](contour260.json) | 268420559 | 73 | 0 | 3 |
| [Tighter shared-noise price](tight260.json) | cebe43bfd | 75 | 0 | 1 |
| [Local real-part retry](local260.json) | f2304ad4f | 76 cumulative | 0 | 0 |

The [first forecast](PLAN260.md), committed at 13cfa0bd4 before
the measurements were rebuilt, required at least 60 rectangle
releases and 50 single-zero disks without an error. It passed.
All 76 original disks had radius .01 and contained exactly one
zero. They refer to zeros already included in the rectangle count.

The second prediction was made after inspecting the first
refusals. [It predicted all three rescues](TIGHTPLAN260.md)
and missed one. Packets 1 and 56 each released a count of five.
Packet 55, level 12 at grading, still failed. Its narrow point
lay near $1.138+12.615i$ on the top edge. Every nonconstant
coefficient decays faster farther right. Using that fact
[locally](LOCALPLAN260.md) raised the count of issued answers
to 76. The last result was six. No new observation entered
either repair. All three stages preceded the creation of the
[reference table](truth260.json) at cb592b3f2 and
[grading](grade260.json) at 5211b043f. The last two releases
are adaptive repairs on the original data.

| Zeros per rectangle | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|
| Number of waves | 1 | 11 | 20 | 38 | 6 |

The independent computation bounded argument increments on
14,176 straight pieces and 304 circular arcs, starting from
the archived coefficients. Reverse increments gave the negative
count in every case. Displacing packet keys by one gave 45 wrong
counts. Equal counts alone cannot bind wave identity. Moving
each disk until its boundary passed through its estimated root
triggered 76 refusals. The six plotted locations on level 12
were checked after grading using separate radius-.0002 disks.

## The controls that mattered

* **The archive fails the original exact assumptions.** All
  620 free coefficients per wave were in the box. All 647
  product identities per wave had nonzero defects as exact
  binary64 numbers. The largest individual defect was below
  $1.10\cdot10^{-15}$. Across all 76 packets the observed
  fixed-gain errors exceeded the nominal bound by about .04%
  to .90%. Even the optimal common offset could not meet it.
  The first correct predictions are empirical successes on
  these tables. The original conditional theorem alone does
  not certify them.
* **The widened model passes retrospectively.** Allow 1% more
  raw error and total absolute product defect $4\cdot10^{-15}$
  per wave at real part seven. All 76 tables meet those limits.
  The [new computation](robust260.json) covers every original
  count and the same 76 disks, with one local retry. Direct
  comparison to the reference coefficients separately bounds the
  actual uniform complex discrepancy by .000219066906 or less.
* **A formula failed beyond its used domain.** The zero-frequency
  product shortcut assumed equal trapezoid widths. The general
  formula in [the tests](test260.py) includes the missing ramp.
  The preserved example and all 192,510 used frequency pairs
  explain why no sealed prediction changed.
* **No universal finite depth.** One [specific integer tape](test260.json)
  fits both constructed products at depth 27. Its two counts
  differ on the full rectangle and on a fixed tangent disk.
  The argument extends to any finite maximum depth in the real
  bounded-error channel by varying the two products with depth.
  This is an obstruction for the class. No archived wave was
  identified as one of these adversaries.

## From a counterexample to a price

![Necessary and sufficient depth for a guaranteed boundary margin](PRICE260.png)

A separate post-grade calculation perturbs only the signed
pair at 4549. It gives a lower bound for waves promised to
stay at least $m$ away from zero in **value** along the
rectangle boundary. The tighter projection gives an upper bound.
For each $0<m\le10^{-5}$ the minimum worst-case measurement
depth lies in an interval no wider than five bits. Halving $m$
adds one bit to each endpoint. Without knowing $m$ a continuous
clearance check can succeed one bit beyond the upper endpoint.
That extra bit is an upper bound. [Proof and exact conventions](MARGIN260.md).

For example, at $m=10^{-8}$ no always-correct observer on this
single magnitude channel can guarantee the count below depth 42,
even if it can choose all the times. Depth 47 suffices with the
stated promise on the fixed grid. These are mathematical prices
for real bounded errors. The integer archive has a quantization
floor. There was no experiment at depth 47 on these tables.

## Cost and verification

* One order-64 channel at real part 7. Last time 8907.93.
  Depth 27 means a raw log tolerance of
  $9.5\cdot10^{-6}2^{-27}$. A fresh acquisition would cost
  778,240 readings and 21,012,480 depth increments across the
  archive. Reusing [the signed attack](stimulus260.json) at
  norm 3665 cost zero additional measurements. The raw integer
  buffer has 6,225,920 bytes. The decoder verifies restoration.
  No extra label, orientation, identity or phase message was
  supplied. Grading uses column digests and a fixed permutation.
* The floating fit used 44 updates. The disk search used
  43,514 Newton value and derivative pairs, 407 distinct
  proposals across the packets and 76 accepted circle tests.
  The three rectangle stages evaluated 5,747, 5,757 and 148
  vertices respectively. The retrospective check used another
  5,938 vertices and repeated the disk search. [Cost log](test260.json).
* OpenCode Go DeepSeek Flash handled [eight complementary
  assignments](delegate260.json) and [three further reviews](reviewmargin260.json).
  Proposed objections and methods were checked locally. The
  original reviewers supplied no reference wave or grade.
* [CompassContour](CompassContour.lean) and [CompassMargin](CompassMargin.lean)
  check 26 local algebraic and order statements. Current
  [FormalGen evidence](../precision_limits260/) links two
  equations for the panel interpolation charge. Strict audit
  with Lean passed. The analytic proof and interval replay
  are distinct from those formal statements.

Use the Lab environment with managed disk-backed Scratch as
TMPDIR. The recorded run used Python 3.14.4, NumPy 2.3.5,
python-flint 0.9.0, Matplotlib 3.11.2 and Lean 4.35.0.
Run from this directory with those dependencies available.

~~~bash
bash ../compass_cpu.sh replay260.py --check
~~~

The [replay](replay260.py) regenerates the two large temporary
tables in Scratch and compares the committed outputs byte for
byte. It ends with the strict FormalGen audit. The first audit
attempt stopped on an invalid Python dictionary union call.
The corrected implementation reran the reference build from
the start. No predictions changed.

## Still open

These are zeros of normalized finite sums built from numerical
lifts and an explicit free-weight class. They do not certify
the zeros of an infinite L-function, the existence of a new
automorphic form, or the behavior of an observed black hole.
Different prime weights can still yield identical normalized
waves. Wave recovery and prime identification remain distinct.

The next experiment should make the Compass **locate every
zero it counts** or return a certified unresolved cluster,
with a cost and a reason for each refusal. Counting 417 zeros
and isolating one per packet leaves 341 without individual
blind certificates. Test whether the observer can predict when
a close pair needs a smaller error budget even if the whole
contour is safe. Reuse the same packets. Separate that local
resolution cost from the maximum-depth bracket above.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay260.py --check
hardware dependency: none
