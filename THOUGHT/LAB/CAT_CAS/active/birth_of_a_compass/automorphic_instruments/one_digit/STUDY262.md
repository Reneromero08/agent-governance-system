# When the Compass can know the midpoint but cannot resolve the pair

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Frozen pilot](PLAN262.md) / [Study 261](STUDY261.md) /
[Disk theorem](DISK262.md) / [Prime witnesses](FANPROOF262.md) /
[Minimum schedules](SITES262.md)

## The result in one picture

The same 10,240 recorded magnitudes fit two finite waves. In
one wave a pair of zeros splits almost vertically. In the
other it splits almost horizontally. Every point in one pair
is at least .009139695467 from every point in the other. A
single answer for the two locations cannot be right to .003
in both worlds. Yet the Compass reported their **midpoint**
within .000807269 without knowing the construction.

![Two possible pairs and their mean](PAIR262.png)

That example is an analytic stress test. On the separately
graded archive of 76 numerical Picard levels, the coarse reader
promised **389 locations** to .003 after refinement. All 389
were delivered. Searching again with the finer measurements
certified **415 of 417**. The two abstentions have no
impossibility proof.

## What the instrument was told

The input is a log magnitude on a single line of the complex
plane, at real part 7 and imaginary parts .87 times the
integers 0 through 10,239. The target is the position of zeros
in the rectangle [.5,6] + i[.435,12.615]. We used the same
radius-68, order-64 signed Gaussian model as [Study 260](STUDY260.md).
The error radius .003 or .001 is Euclidean distance in that
plane. The prime-weight tolerance remains .03.

The reader knows the shared model, error budget, frequency grid
and sample order. It has to eliminate an unknown constant gain.
No measured phase, assignment label, clean column, reference
coefficient, earlier center or answer-dependent orientation
entered a blind decision. The archive, prior totals and the
earlier hard construction were known to the designer. This is
a new observation protocol on old data. It is not an external
generalization test.

| Decision | Local commit |
| --- | --- |
| Freeze the protocol before rebuilding the pilot | ea59a1ecf |
| Seal the perturbed fits and residual prices | d33241f0b |
| Seal anonymous disks and predictions | c70094e1a |
| Seal the tilted mean price | dbc785064 |
| Seal delivered locations and refinements | 7836abb00 |
| Grade against independently enclosed zeros | d307a2c2a |

## What the observer learned before paying for precision

![Pilot, forecast and final counts](PILOT262.png)

| Radius | Coarse alone | Elementary forecast | Disk forecast | Delivered | Fresh search after purchase |
| --- | ---: | ---: | ---: | ---: | ---: |
| .003 | 109 | 381 | 389 | 389 | 415 |
| .001 | 7 | 229 | 258 | 258 | 347 |

[The coarse search](scout262.json) isolated 411 zeros, with
complete counts on 69 packets and partial results on seven.
It used boundary moments, subdivision and a local search when
the count was unavailable. The reader derives a lower bound on
the zero-free factor from two isolated circles. The price of
its next reading uses a two-way disk comparison that is sharp
for the analytic information supplied, for one or two zeros.
A cubic [counterexample](law262.json) rejects a direct extension
to three. The forecast kept the pilot result whenever better.

The fine calculation checked all 76 residuals against the
declared .00720 joint cap and the coordinate cap, then checked
each promised comparison. All passed. It matched all 411 pilot
disks to their finer counterparts. One had no new usable price.
For the others, a root of a fitted polynomial could be enclosed
to a billionth. Treating that enclosure as the error in the
*true* root failed **410 times out of 410**. Charging the model
error covered all measured discrepancies. The largest actual
error upper bound among the 411 retained decisions was
.000065845968, a retrospective measurement.

The [independent grader](grade262.json) checked 5,896 pilot
circles and 9,014 final circles against reference enclosures
of radius one ten-billionth. Swapping each pilot disk onto
each of the other 75 waves gave 12 accidental hits in 30,825
tries. No incorrect binding passed an entire packet.

At .003, 22 tracked cases were conservative and four additional
zeros were newly located to target. At .001 the corresponding
counts were 88 and one. Both remaining .003 abstentions were
absent from the pilot and were recovered to larger radii later.

| Pilot packet | Level after grading | Reported complex center | Radius |
| ---: | ---: | --- | ---: |
| 5 | 28 | .510706 + 2.201996i | .004096 |
| 47 | 39 | .524358 + 9.703564i | .006144 |

Both lie near the left edge where uncertainty in high frequencies
is amplified. The current upper accounting often sums absolute
values before allowing for phase. The next test should use a
single shared sensor-error vector to price a directional complex
response around **all** the candidate circles. These two are
known hard cases. A new blind forecast cannot treat their graded
reference positions as pilot input.

## A blind mean and a failed adversarial prediction

The common test column had the original depth-27 readings.
The reader located five single zeros and a group of two
centered at .749951 + 9.999981i. The group had an inner radius
of .049152 and a certified factor lower bound above 1.03258.
Multiplying by a zero-free exponential changed how accurately
the reader could evaluate the mean without moving any zeros.
The [three prices](centroid262.json) for error in the mean were

| Method | Certified radius |
| --- | ---: |
| Contour log ratio | .009238397 |
| Divided difference without weighting | .009510040 |
| Divided difference with fitted complex slope 1.983971 + .127878i | .000807269 |

The reader kept the group unresolved. In the exact continuous
product model it could quote sufficient future depths 35 and
39 to match both roots at .003 and .001. These are conditional
calculations. No deeper observations were made. The three
original test waves agreed with every pilot circle and mean
price. The later two coordinated waves passed independently too.

After grading, [a frozen attack](COHERENT262.md) adjusted 139
weights and their conjugates together. It increased the
minimum distance across the two pairs, but my prediction that
the two means could separate by .0001 failed. A subsequent
[angular test](FAN262.md) showed **why**. With these directions,
this baseline and gain one, the largest possible separation
was below .000062026 even allowing arbitrary complex direction
and paying for nonlinear error. This upper bound has additional
prior information. It does not replace the blind number above.

## The cost depends on which answer is needed

![Complex direction bounds and the cost of the reduced proof](HEX262.png)

[Exact support analysis](SITES262.md) proves that preserving
all ten optimal estimates in the linearized experiment requires
603 distinct time indices, even on an adaptive zero-reply path.
The proof uses signed optimal multipliers and two indistinguishable
perturbations for each missing row. The threshold is exact and
some strict changes are extremely small.

The Compass could instead optimize the bound on the final
quantity. The [chosen calculation](cut262.json) retains three
midpoint projections and two amplitude prices. They share
384 times, 3.75 percent of the full grid. On these readings
the maximum possible separation of the two means is between
.000060275071 and .000061940583. The [7,521-byte message](wire262.json)
includes all selected readings, time indices and signed
coefficients. A [fresh process](read262.json) replayed the
upper certificate with the public model and the message.
It did not consult other samples. The schedule was selected
after the original full experiment. No count of 384 was
provided or targeted. A smaller nonlinear certificate
could still exist.

## Cost ledger and checks

* The archived acquisition already existed. The packer rounds
  to a multiple of 990,926 integer ticks for the depth-24
  pilot. This fits the eightfold error allowance. A depth-27
  upgrade costs three increments per site. The original
  1.01 measurement multiplier and absolute product defect
  of 4e-15 remain charged. The 43-bit quotient and 20-bit
  remainder round-trip all 778,240 readings. Column positions
  bind the upgrades without an answer label.
* At .003 the reader would stop early for pilot packets
  9, 46 and 70, corresponding to levels 57, 2 and 48.
  It requests 73 upgrades. The cost is 20,920,320 depth
  increments instead of 21,012,480 and 48,414,720 transmitted
  bits plus a 76-bit mask instead of 49,029,120 bits.
  At .001 all packets require upgrades and the same protocol
  still sends the mask. All historical readings were opened
  for grading, including the three controls costing another
  92,160 increments. No historical sampling cost was recovered.
* The coarse and fine [search logs](fine262.json) record
  18,334 and 5,938 boundary vertices, 16,016 and 16,086
  disk queries, and 24,145 and 34,811 paired evaluations.
  The analytic test uses one more simulated column of
  10,240 measurements at depth 27. It is shared across the
  five analytic worlds. The optimizer saw the full design.
  All ten [proposal histories](rays262.json), including
  violations during row selection, are preserved.
* The [Flash panels](delegate262.json) and [three additional
  reviews](sitesreview262.json) used OpenCode Go DeepSeek
  Flash in Complementary mode. Fourteen assignments supplied
  independent derivations and objections. The local checks
  adjudicate them. The branch retained the failed midpoint
  forecast, the cubic counterexample, the 32-bit overflow,
  the 410 false tiny error bars, and changed and truncated
  message controls.
* [FormalGen](../precision_limits262/) verifies two exact
  equations and three chained values at margin one half.
  The strict Lean audit passed. [CompassDisk](CompassDisk.lean)
  and [CompassSites](CompassSites.lean) check 13 and six local
  statements respectively. The analytic proofs, inverse
  matrices, optimization and interval computations have
  separate checks. There is no end-to-end Lean proof.

## Replay and scope

Run from this directory using the managed disk Scratch
environment of Study 260, Python 3.14.4, NumPy 2.3.5,
SciPy 1.16.3, python-flint 0.9.0, Matplotlib 3.11.2 and
Lean 4.35.0. The launcher limits concurrency and priority.
The first command covers the frozen pilot, independent
grading, first adversarial tests, formal receipts and
first two charts. The loop covers the subsequent schedules,
message, extra Lean checks and third chart.

~~~bash
set -e
bash ../compass_cpu.sh replay262.py --check
for stage in sites262 support262 cut262 wire262 read262 hex262
do
    bash ../compass_cpu.sh "$stage.py" --check
done
~~~

These are finite normalized waves. The archive concerns
numerical Picard lifts. The constructed worlds give actual
indistinguishability in the specified finite product model.
No new bands were used. Nothing here identifies arbitrary
Maass eigenforms, proves the existence of a physical black
hole state, or locates a zero of an infinite L-function.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay262.py --check
hardware dependency: none
