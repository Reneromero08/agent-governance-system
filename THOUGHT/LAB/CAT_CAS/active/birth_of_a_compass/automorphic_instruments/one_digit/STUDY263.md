# Which features of a wave survive an unknown gain?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Previous study](STUDY262.md) / [Proof and assumptions](DUAL263.md) /
[Archive plan](PLAN263.md) / [Analytic plan](GAIN263.md)

## What remains visible

Two pairs of zeros can give exactly the same recorded log magnitudes
with allowed errors, even when the closest roots between the pairs
are more than .009 apart. A reader cannot promise both individual
locations to .003 on that input. **It can still know the midpoint
much more precisely.** On 308 chosen sites the largest possible
distance between compatible midpoints lies between .000060359893
and .000061192095. The upper bound covers every admissible transcript
in this constructed family. The lower bound comes from two actual
waves and an identical integer transcript.

![Two different pairs and the three increasingly precise bounds](PAIR263.png)

This distinction matters for the Compass. A failed attempt to identify
the individual roots need not force abstention about their sum. The
observer can change the question and state exactly how accurate the
new answer is. The uncertainty depends on which feature we ask for,
on the shared structure and on what the measurements preserve.

The analytic example uses a known baseline with a double zero at
$.75+10i$, 139 independently adjustable outer prime directions, a
free constant log gain and a uniform error per site. It is a mathematical
test inside the finite product model. The following archive experiment
uses **only the original 76 numerical Picard levels**. No new bands
or external data were added. These are separate results.

## Archive test

The same single channel records log magnitudes at $7+.87ij$ for
$j=0,\ldots,10239$. The observer asks where the finite normalized
order-64 wave vanishes inside $[.5,6]+i[.435,12.615]$. It sees no
phase readings, clean coefficients, label, true branch or reference
location. The .003 and .001 tests concern Euclidean distance in
the complex plane. The tolerance on a prime weight is still .03.

The old method charged the effect of uncertainty on the entire
wave. The new one asks how the same real measurement errors could
move the wave at a particular complex point. Its weights sum to
exactly zero, cancelling the unknown gain. At each candidate center
the reader checks the price of the projected measurement errors,
the remaining coefficient errors and the variation around the
circle. A positive margin certifies one zero inside it.

| Fixed fits and centers | .003 coarse | .001 coarse | .003 fine | .001 fine |
| --- | ---: | ---: | ---: | ---: |
| Earlier summed bounds | 109 | 7 | 415 | 347 |
| New weights, worst residual half-span | 175 | 13 | 416 | 388 |
| New weights, recorded signed residual | 357 | 105 | 417 | **415** |
| After directional repair on two cases | unchanged | unchanged | 417 | **417** |

There were 411 coarse disks, 417 fine disks and 417 independently
enclosed roots. The coarse count was certified on 69 columns.
Retrospectively 71 already contained every reference point in their
listed disks. A blind reader cannot use that hindsight. The two
controls and the signed method kept the same identity inside every
smaller disk. The largest measured error of any fine center was
at most .000128973928.

All three original numerical forecasts passed. The two .001 misses
were preserved in [the first grade](grade263.json). Their actual
errors were small, but the first bounds left too much latitude.
We then [registered a repair](TILT263.md). Opposite directions in
the complex plane can use different real weights. Give each of
32 directions its own row, optimize the worst error first, then
test how much it helps to use the signed residual during design.

![Locations and two repaired radii](ROOTS263.png)

| Level | First bound | Reweighted without residual in design | With residual in design | Direct error upper |
| --- | ---: | ---: | ---: | ---: |
| 28 | .001155 | .000177 | .000158 | .000077596852 |
| 39 | .001771 | .000316 | .000277 | .000128973928 |

Both controls closed both misses using the same observations.
Most of the improvement came from reweighting. The residual improved
the final radius on both. The program paid for 1,024 directional
checks across the two designs and eight snapshots on each of two
cases. It needed zero extra sensor readings or transmitted bits.
The 417/417 result at .001 is a **post-grade repair**. The
initial forecasts, prior hard cases and archive were familiar to
the designer. Neither result measures external generalization.

### What it would cost to run

The pilot touches all 778,240 sites. Position binds each refinement.
A depth-24 pilot uses 43 bits per site. A depth-27 upgrade adds
three depth increments and 20 bits per site of the selected column.
One 76-bit request mask is included in each adaptive policy.
The largest certified primary radius was .002985.

| Request | Columns upgraded | Depth increments | Total transmitted bits | Fine controls beyond policy |
| --- | ---: | ---: | ---: | ---: |
| .003 | 42 | 19,968,000 | 42,065,996 | 34 columns |
| .001 with repair | 73 | 20,920,320 | 48,414,796 | 3 columns |
| All fine, fixed | 76 | 21,012,480 | 49,029,120 | 0 |

At .003 the previous policy would have upgraded 73 columns.
The new policy saves 952,320 depth increments and 6,348,800
bits against that policy. All 76 fine columns were actually
opened for the control experiment. Relative to .003 deployment
this accounts for another 1,044,480 depth increments and 6,963,200
bits. The .001 comparison instead adds 92,160 increments and
614,400 bits. The same control run serves both. These are replay
budgets. Historical data collection was already paid for. The
old disk search, phase grid and fit costs remain those recorded
in [Study 262](STUDY262.md). Source, known model, shared decoder
and local computational work are separate from sensor traffic.

## Gain challenge and its falsifier

The five former weight vectors all had nonzero sums. I predicted
the original 384 times could no longer meet a .000062025793 midpoint
diameter if gain became free. **That prediction failed.** With new
weights, just 308 of those times suffice. This separates a limitation
of the old estimator from an information limit of its measurements.

[The design](opt263.json) fits ten projections on the old and full
grids without reading a single observed value. The [interval proof](DUAL263.md)
verifies the primal and dual basis for each. To attain the ten
individual tangent optima simultaneously, even an adaptive reader
needs exactly 363 sites on the old grid or 656 on the full one.
Each optimum has 140 indispensable times. These exact counts concern
an idealized **linearized** model and separate precisions. The
[four-site counterexample](check263.json) shows why the same
necessity conclusion fails for a single maximum-error objective.

The finite reader has a different job. Of 247 subsets of the eight
midpoint directions, always including two value directions, 94
qualified on the old grid and 131 on the full grid. We selected
the smallest qualifying union within each fixed menu of prices.
The old-grid solution wins because refitting changes which times
can be shared. The full grid includes that solution too, so its
429-site choice is evidence of a limitation of the selection
procedure. **308 is an upper bound on the cost.**

All entries in the next table are diameters in millionths of a
unit in the complex plane. The same single sensor cap applies
on both grids. The first column of bounds uses explicit opposing
waves on all original sites, which remain compatible after thinning.
The nominal upper is for the common integer transcript. The last
two upper bounds hold for arbitrary compatible transcripts.

| Grid to chosen times | Witness lower | Nominal upper | Whole circle upper | Residues and moments upper |
| --- | ---: | ---: | ---: | ---: |
| 384 to 308 | 60.359893 | 61.238025 | 114.807184 | **61.192095** |
| 10,240 to 429 | 60.333248 | 62.014188 | 115.361796 | **61.976622** |

The proposed full-grid diameter below 65, agreement to within
5 percent, and ten verified linear certificates all held.
[Both opposing pairs](challenge263.json) passed direct interval
checks against the same integer readings on their own entire grids.
The minimum distance from a root of one wave to either root of the
other exceeds .00914 in each case. A common pair of .003 answers
is impossible since twice that radius is only .006.

### Why a stronger guarantee became possible

A large error around a circle need not move the sum of the zeros.
Only one coefficient of each power in a logarithm expansion enters
that sum. The [registered refinement](JET263.md) kept those coefficients
through sixth order, including the interaction of the unknown mean
wave with the difference of the two possibilities. Bounding the
higher derivatives separately gave 64.177627 millionths on the
308 sites. Reusing two already measured moments lowered that to
61.192095. The first three orders alone, with a bound for all
higher terms, gave 61.680450. No extra sensor was needed.

The result is uniform in this finite family. The ratio of upper
to lower on the 308 sites is below 1.014. It is a bracket for
the **worst compatible midpoint diameter**, which is a property of
the measurements. A worst-case radius for a point estimator is a
different quantity. The same two waves give a lower bound of only
half their separation for that radius.

### From a diameter to an answer

The [point decoder](pick263.py) receives 308 log readings. It centers
them, proposes a surrogate, rechecks the allowed errors at all
sites, then calculates its midpoint using the first ten residue terms.
It checks the tail and returns an offset from $.75+10i$ with a
uniform radius of .000061192097. Failed verification forces
abstention. The point guarantee assumes a compatible input.
The program cannot certify physical existence from a successful fit.

The [off-baseline test](PICK263.md) used two constructed coefficient
vectors and one exact translation. Reading errors were 99 percent
of the allowance before integer rounding. [Direct grading](direct263.json)
checked each original log magnitude and enclosed both zeros separately
using the earlier independent polynomial. The first and translated
columns produced the very same fitted vector and answer.

| Log gain hidden from reader | Returned real offset | Returned imaginary offset | Error upper |
| --- | ---: | ---: | ---: |
| 3/8 | .000051837288 | .000074779922 | .000000000207 |
| 7/8 | .000051837288 | .000074779922 | .000000000207 |
| -5/8 | -.000179619428 | -.000018117139 | .000000000157 |

The small observed errors do not improve the worst-case guarantee.
The simulator seeds and construction are known. These are two
analytic controls and one translation, with no new archive data.

Each 308-site call uses 8,316 depth increments and 19,404 reading
bits. The cached schedule costs 4,329 bits and its five certificates
cost 35,000 bits. With each field separately byte-aligned the first
call totals 58,744 bits before the response. The 429-site alternative
uses 11,583 increments and 68,056 padded bits including schedule
and prices. The old common column used all 10,240 values for the
full lower test, with the 384-site test sharing that column.
The three extra decoder controls charge 924 delivered values, 24,948
depth increments, 58,212 reading bits and 243 reply bits. Two
40-bit offsets and one status bit suffice per reply at a fixed
public radius. The 63-bit input field applies to recorded values
in range. The mathematical diameter bound allows arbitrary gain,
while unrestricted absolute gain cannot be serialized in fixed
width without a convention such as recentering.

## Evidence and replay

| Milestone | Local commit |
| --- | --- |
| Freeze, coarse and fine decisions | 35e1fd104, 26c86832f, 3713f4344 |
| Independent grade | 5135a1d75 |
| Free gain plan, support proposals and designs | b4ce8e659, 0c1c55652, d863fb882 |
| Nonlinear witnesses | 1b4aeda3d |
| Repair plan, decisions and separate grade | 0b8093ee6, cf259575b, cb4f6607e |
| Paired Lean and FormalGen evidence | 473cb9d3e, e6e0489bb |
| Residue plan and interval transfer | a4a32c97a, 7e3fab1e8 |
| Sparse reader, control data, answers and grade | 0bd7caac6, 76236fe4f, 41c797f28, 131c58a37 |

[OpenCode Go Flash](delegate263.json) and the [additional jet
review](jetreview263.json) supplied 14 complementary assignments.
The local checks retained the vector counterexample and rejected
a proposed cubic shortcut that missed the changing baseline.
The 15 new [Lean lemmas](CompassGain.lean) and six reused
[site lemmas](CompassSites.lean) cover algebra, cancellation and
conditional lower-bound arguments. [FormalGen](../precision_limits263/)
checks two linked arithmetic equations at three exact inputs and
the associated numerical evidence. The full contour proof, root
certificates and matrix inverses rely on separate mathematics
and interval verification. This is not an end-to-end Lean proof.

Run from this directory in the [Study 260 environment](STUDY260.md)
using managed disk Scratch, Python 3.14.4, python-flint 0.9.0,
NumPy 2.3.5, SciPy 1.16.3, Matplotlib 3.11.2 and Lean 4.35.0.
The first command replays the archive, lower witnesses,
signed and directional prices, strict proof audit, residue comparison
and figures. The remaining three replay the later sparse point test.

~~~bash
set -e
bash ../compass_cpu.sh replay263.py --check
for stage in off263 pick263 direct263
do
    bash ../compass_cpu.sh "$stage.py" --check
done
~~~

## What remains open

The next question is how many times are **necessary** for this
nonlinear diameter when the reader can choose its own schedule.
A promising test is to optimize all selected signed rows together
under a shared budget and oppose the design with actual compatible
integer tapes. A failure of one pricing method alone cannot certify
necessity. The point radius also has almost a factor-two gap.
The broader problem of arbitrary finite waves includes collisions,
unresolved orientations and near-boundary roots. There is no
inference here of an infinite L-function zero, a new Maass form
or a physical black hole state.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay263.py --check
hardware dependency: none
