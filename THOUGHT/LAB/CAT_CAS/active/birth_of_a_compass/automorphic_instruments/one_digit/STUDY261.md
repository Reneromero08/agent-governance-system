# Study 261. When can the Compass resolve two complex zeros?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Study 260](STUDY260.md) · [Frozen location test](PLAN261.md) ·
[Shared-tape challenge](CLUSTERPLAN261.md) · [Precision proof](RESOLUTION261.md)

**The Compass located all 417 zeros in the selected rectangle
across 76 finite waves using the existing measurements.** It
also detected a pair it could
count but could not separate in a different, deliberately
ambiguous example. Both results depend on using the complex
plane. A single real magnitude channel feeds the instrument.

![One set of readings and two possible axes of separation](SPLIT261.png)

## A count, a midpoint and a split cost different amounts

Look at the diamond at $.75+10i$. In one admissible wave a
zero occurs there twice. Increase one signed prime weight
and decrease its conjugate by the same amount. The diamond
splits into two nearly horizontal points. Reverse the changes
and it splits almost vertically. The construction uses prime
norm 4549 and a change of only about .000142 per weight.
One .03-accurate weight report could cover all three worlds.

Every one of the 10,240 log readings can be **identical** in
all three worlds at depth 27. The rounded common tape passed
30,720 direct checks with worst error below $6.375\cdot10^{-14}$.
Even if the observer could choose any other time on this same
line, the continuous error intervals would still overlap.

The [blind reader](cluster261.py) received only that column of
integers. It recovered a total of seven in the rectangle,
isolated five, and left two unlocated after its ordinary radius
search. A predeclared retry enlarged only the candidate group
radii. Its first additional check certified a disk centered at
$.749950+9.999982i$ with radius .065536 and count two.
The grader checked [all three worlds](worlds261.json) by
independent argument increments in both orientations, including
63 separate circles and 286 accepted arcs. The crude four-corner
path gave zero. The [decision](cluster261.json) was sealed at
5768c4fe7 before comparing it to the three functions.

The certified disk is wider than the impossibility threshold.
Every green point is over .00784 from every orange point.
No unordered pair can match both possible answers to accuracy
.003. A smaller group disk might still exist. Exact coincidence
is undecidable by any always-terminating procedure restricted
to finitely many positive-error readings here. A tiny nonzero
split can preserve all the replies of the double root.

The construction is a mathematical counterexample in a free
finite product model. It adds no spectral band or eigenlevel.
The 139 adjustable signed pairs were chosen above half the
maximum norm so each affected a single term. A preliminary
four-column attempt violated the weight box. A distributed
linear solve stayed inside it with maximum absolute weight
below .503. This leaves the best possible sparse construction
open. The double-zero location and perturbation family were
chosen before the challenge. The observer received neither.

## A quantitative difference between two questions

For a fixed small disk promised to contain a well-isolated
pair, compare estimating the midpoint with locating both
zeros to the same absolute accuracy. The two tasks use the
same observer and the same class of continuous waves.

| Accuracy | Midpoint depth | Pair depth | Minimum saving in depth |
|---:|---:|---:|---:|
| .00002 | 28–41 | 43–50 | 2 |
| .00001 | 29–42 | 45–52 | 3 |
| .000001 | 32–45 | 51–59 | 6 |
| .000000001 | 42–55 | 71–79 | 16 |

Each interval brackets the optimal worst-case maximum depth.
The first endpoint is necessary and the second is sufficient.
Each extra depth halves the allowed error. At a tolerance of
one millionth the midpoint can tolerate at least 64 times as
much measurement error at integer depths. The proof prices
the whole class. It does not describe a high-precision replay
of the depth-27 archive.

![The two scaling laws](CENTER261.png)

Near a double zero, an additive change of size $d$ to the
wave separates the roots on a scale of $\sqrt d$. Their
first displacements cancel when averaged. A contour integral
makes that cancellation quantitative even without knowing
which root moved which way. The [proof](RESOLUTION261.md)
brackets the optimum within eight depth bits for the pair and
thirteen for the midpoint. Halving the requested distance
shifts both pair bounds by two depths and both midpoint bounds
by one. The exact minima inside these intervals remain open.
The observer is given the isolation promise in the theorem.
The blind seven-zero challenge was given no such promise.

## The 76 numerical Picard levels

The 76 columns are the same anonymized, perturbed observations
used in Study 260, including the signed perturbation at norm
3665. Each is an order-64 log-magnitude channel
with shared unknown gain at $s=7+.87ij$, $0\le j<10240$.
The target rectangle is $[.5,6]+i[.435,12.615]$ in the argument
of the normalized finite wave. The eigenlevels are fixed. The
.03 per-weight target is unchanged. Location radii are distances
in the complex plane, separate from that target.

The designer already knew the earlier total and some centers.
The new observer regenerated the counts from the fits without
loading previous centers, counts, identities, reference weights,
phase measurements or clean log columns. It inherited the widened
model fixed after Study 260 found small discrepancies in every
numerical table. That allowance is 1% extra raw error and
$4\cdot10^{-15}$ total coefficient defect per wave at real part
seven. The strict nominal observation and product assumptions
fail on all 76 archived tables. The [original audit](STUDY260.md)
and [reference checks](truth260.json) preserve these failures.

![All archived locations and the effect of the local cost](MAP261.png)

| Search on the same inputs | Single-zero disks | Complete packets |
|---|---:|---:|
| Original 60 starts and fixed .01 radius | 400 | 63 |
| Same starts, local radii and per-frequency caps | 406 | 66 |
| Boundary moments with the caps | 413 | 73 |
| Add independent subdivision on three packets | 417 | 76 |

The location protocol was committed at 5bdcb78de. The
[decisions](locate261.json) were sealed at c03fac8b3.
The [grader](grade261.py) rebuilt the reference from the
archived coefficients after the seal. The [results](grade261.json)
at f14bf1616 give zero mistakes, including controls. Of the
417 locations, 336 were outside the previously published
disks. The data are reused throughout. No claim of fresh
levels or independent experimental observations is made.

### How the search works

1. Follow the boundary in the complex plane and count the
   turns of the estimated wave around zero with error bars
   on the entire path. Packet 55 needs one local retry.
   Connecting only the four corner values fails on all 76.
2. Integrate powers of the scaled coordinate times the
   logarithmic derivative of the estimated polynomial around
   the boundary. The argument principle gives power sums of
   the enclosed zeros. Newton identities give a polynomial
   with those roots. Quadrature and Newton polishing supply
   candidate centers. They have no authority to certify a root.
3. Use 8 to 256 Gauss nodes per side, doubling as needed.
   Three packets still lack four locations. Subdivide along
   the longest side down to depth ten, discard cells proved
   empty and use the remaining centers as seeds. Packets
   5, 47 and 56 gain one, two and one disks respectively.
4. Round centers to millionths. On a circle of radius $r$
   around a center, expand the estimated polynomial in local
   powers with coefficients $p_i$. Count $k$ only if
   $|p_k|r^k$ exceeds the sum of every other absolute term
   plus the series remainder and a bound on wave error over
   the whole disk. Rouché gives the count. Demand positive
   rounded slack, strict containment and disjoint disks.
   Stop when their counts exhaust the certified total.

The search fits a degree-140 polynomial about $3.25+6.525i$.
The independent grader uses degree 184 about $3+7i$ and
encloses changes of argument on arcs of the reference wave.
It verified 1,364 unique control and result circles across
5,456 accepted arcs. It separately enclosed all 417 reference
roots within $10^{-10}$ and bounded the largest distance to a
proposed center by .000128974. All half-radius checks passed
on these tables. This last observation is retrospective.

### Where tighter error accounting mattered

The [first calculation](prices261.json) mixed a projection
already expressed in trillionths with dynamics and residual
charges in ordinary units. On the first packet it reported
5,680,342,682 ticks instead of 7,099,549,320 for the joint
coefficient price. The envelope check caught the discrepancy
before the search. The [corrected calculation](prices261.py)
multiplies both terms by $10^{12}$ before upward rounding,
replays every rejected price as a negative control and checks
the earlier envelope on all 76. Only [the corrected
budgets](budget261.json) entered either reader.

Use the [Study 260 bounds](CONTOUR260.md) with raw allowance
$1.01\epsilon_{27}+4\cdot10^{-15}/.61$. The last term pays
for the coefficient defect in the measured logs. The residual
check gives a coordinatewise error at most $8\cdot10^{-14} v$.
Propagate this through the product identities to obtain
individual absolute error caps $u_m$ at real part .5.
The shared noise calculation gives a smaller joint cap $J$
on the sum of those errors.

For a disk whose leftmost real part is $x$, charge

$$
\max_{0\le e_m\le u_m,\;\sum e_m\le J}
 \sum_m e_m(m/5)^{-(x-.5)/2}
 +4\cdot10^{-15}(4624/5)^{(7-x)/2}.
$$

Round $x$ left on a grid of width $1/256$ and round positive
prices upward. Move any allowed error mass to the slowest
decaying available term first. This solves the displayed
relaxation exactly before rounding. It does not assume the
adversary can attain every combination. The separate final
term carries the raw coefficient defect into the target wave.
The search also takes the smaller of this bound and the valid
slowest-decay comparison.

| Bound on the same proposed centers | Certified | Within .003 | Within .001 |
|---|---:|---:|---:|
| Uniform on the rectangle | 416 | 215 | 13 |
| Apply slowest decay to the full bound | 416 | 250 | 29 |
| Joint budget with per-frequency caps | 417 | 415 | 347 |

Only levels 28 and 39 need the wider .004096 and .008192
disks. The numerical centers could be much better than the
worst-case certificates, as the grading shows. No lower bound
for those two particular levels follows.

### The binding control

The [control suite](test261.json) checked every disk against
the other 75 waves using the independently enclosed roots.
Of 31,275 wrong pairings **two passed**. One disk each from
levels 58 and 21 also contains a zero of the other wave near
$1.005+.895i$. A single cyclic shift caught neither coincidence.
No wrong wave passed a whole map. Repeating every candidate
twice left all 76 disjoint sets unchanged. These tests concern
the specific predictions and the finite archive.

## Costs and verification

* The observer reused 778,240 magnitude readings, 10,240 per wave at depth
  27. New archive measurements, new bands and side messages
  were all zero. A fresh purchase on this grid would cost
  21,012,480 depth increments. The signed 64-bit buffer totals
  6,225,920 bytes. The 44-step fit checks tape restoration.
  Digests bind columns at grading. No phase, clean identity
  or branch message is passed to the observer.
* The main archive search used 5,938 boundary vertices over
  all attempts, 214 quadrature passes, 26,560 sampled values
  with derivatives and 8,251 polishing pairs. It performed
  763 local cell expansions, 297 exclusions, 417 distinct
  disk expansions and 6,035 disk queries. The control used
  43,514 Newton pairs plus 1,501 final value and 1,485 final
  derivative evaluations, 407 unique proposals, 407 disk
  expansions and 6,285 disk queries. Fewer paired evaluations
  do not establish faster wall time.
* The analytic test charges one extra **simulated** column
  of 10,240 sites, 276,480 depth increments and 81,920 bytes,
  identical across all three worlds. It used 95 boundary
  vertices, 2,723 moment and polishing pairs, 333 cell
  expansions, 168 disk checks plus one group retry. The grid
  control used 500 Newton pairs, 17 final pairs and 133 disk
  checks. Construction and grading are outside the observer.
* OpenCode Go DeepSeek Flash contributed [eight complementary
  assignments](delegate261.json) and [three checks of the
  analytic bounds](review261.json). The implemented method,
  constants and decisions were reconciled locally. The matching
  argument needs the zero-free polynomial factor.
  The midpoint estimate needs both the precision threshold and
  the upper limit on the target radius.
* [FormalGen](../precision_limits261/) verifies two exact
  equations and three transfers, with linked receipts and a
  strict Lean audit. [CompassResolve](CompassResolve.lean)
  checks eleven local lemmas. [CompassCenter](CompassCenter.lean)
  checks six more in the later analytic extension. The argument
  principle, Rouché comparisons and interval inequalities have
  separate derivations and executable checks.

From this directory use the managed disk Scratch environment
with the Study 260 dependencies, including python-flint 0.9.0
and Lean 4.35.0. The first command replays the blind experiments,
controls, formal receipts and first two charts. The next two
check the subsequent midpoint calculation and its chart.

~~~bash
bash ../compass_cpu.sh replay261.py --check
bash ../compass_cpu.sh center261.py --check
bash ../compass_cpu.sh midplot261.py --check
~~~

## What is still missing

Counting zeros of a normalized finite sum makes no assertion
about the existence of a Maass form with arbitrary chosen
weights, the infinite continuation of an L-function, or an
observed gravitational singularity. The next instrument should
derive a safe midpoint and radius directly from its group
certificate, decide whether separation is affordable and
refuse unsupported individual locations. In particular, the
isolated-pair price theorem assumes a disk and a factor bound
that the autonomous reader still has to earn. The optimal
sample count, precision and channel tradeoff remains open.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay261.py --check
hardware dependency: none
