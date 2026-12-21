# When can neighbors agree on a direction?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B overlap.py --verify && python3 -B overlap_check.py && python3 -B overlap_view.py
Research-Gate: diagnostic overlap, direction recovery and transfer

[Translate a route](overlap.html) · [Frozen plan](OVERLAP_PLAN.md) · [Measurements](overlap.json) · [Independent audit](overlap_audit.json) · [Earlier test](EDIT_ROUTE.md) · [Goal](GOAL.md)

**The observer learned which exits correspond across stations.**
On the 3D example whose renamed ports defeated [012](EDIT_ROUTE.md),
shared neighbors restored the correct local rank of three. Independent
port shuffles at every station also worked. Across the successful
controls, the audit confirmed every entry of 558 local direction maps.

**Three did not emerge as a preferred dimension.** The same inference
returned two, three or four on the corresponding aligned controls.
None of 15 networks constructed without spatial coordinates admitted
the proposed local translation rule or sustained cubic volume growth.
One known 3D network passed the growth test and defeated the direction
model. The two tests measure different things.

## What the observer sees

Keep one marker two steps from home. The mobile observer can distinguish
local ports, read the arrival port after a hop, remember instructions
and deliberately retrace them. Each station may number its exits
independently. No coordinates, family, station IDs, translation table,
dimension or network size go to the solver. The simulator translates
the two placement instructions when port names change, to keep the
same physical marker for each paired comparison. Any nonreversing
two-step placement can be used in the procedure.

At each center, enumerate routes through three steps, excluding
immediate reversals within each route. Record departure and arrival
ports on a discovery trip and retrace it. Compare routes u and v by
following u and reversing the recorded v, including the common path
from the marker to the center. Check every arrival against the
expected departure on v. Sense the fixed marker, then undo the
actual trip even on a miss.

The arrival checks are essential. A local number can mean a different
link at the wrong station. If the marker was reached and every check
passed, the reverse segment read forwards is exactly v starting at the
marker. Determinism proves the endpoints coincide. With independently
shuffled ports, a sensor-only rule would have counted **58,052 false
meetings** over the panel. All paired-port decisions agreed with direct
endpoint checks. Disabling the marker erased the positive replies.

Group equal endpoints as in 012. For two places at even distance through
two, count how many of their immediate neighbors they share. This is
observable because all their neighbors are within three steps. The
solver receives those counts, the local two-step incidences and common
neighbor counts for pairs of first neighbors. It does not get names
for the outer shell. The observer retains route equivalence classes
to recognize revisits when transporting the inferred directions.

## How alignment is learned

The center's numbering is arbitrary. Choose it once as the reference.
For each of its p neighbors try every permutation from reference
directions to that neighbor's local exits, insisting that the direction
just used maps to the reverse exit. Without shared-place information
there are ((p−1)!)^p such assignments. For five ports that is 7,962,624.
This count drops all evidence except the back links.

**The hypothesis supplied to the solver** is the alternating translation
law from 012. A step of type a adds a formal vector sₐ on one layer
and subtracts it on the other. No values for these vectors or their
rank are given. This is a restrictive model of how directions compose.
The two-layer calibration generators implement it by construction.

Let X(a,b) be the observed place reached by a proposed pair of directions.
Its proposed displacement is sₐ−sᵦ. Let M(a,c) count the shared
neighbors of the center's first neighbors a and c. For every b, the
places X(a,b) and X(c,b) must have precisely M(a,c) common neighbors.
Subtracting the same displacement preserves the count. Equivalently,
the count is the multiplicity of the appropriate shift difference
among all ordered pairs. This constraint eliminates incompatible
permutations as each neighbor is added.

For each surviving assignment identify equal two-step displacements,
reduce the resulting linear equalities over the rationals and remove
the one common offset. This yields the candidate dimension. Reject
extra predicted identifications, inconsistent parity or a wrong
overlap count for **any** pair of two-step sites. We search the full
remaining space. A unique solution is required before moving on.
These tests are complete for the stated fitting procedure, which
uses only relations forced by two-hop equalities. They do not exhaust
all possible models of space, torsion or additional hidden relations.

Repeat the local fit around each distinct center within two hops.
Compose the learned translations to assign directions at every site
through three hops. When two routes reach the same site, require the
same translation table. Also compare the direction relations after
changing reference frame by exact row reduction. On the scrambled
3D control all 22 fits agreed, including 56 repeat visits. Of 55
direction tables, 54 differed from the identity.

For example, at its first neighbor reached by reference exit 0,
the scrambled 3D control uses the following translation.

| Marker direction | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Exit at that neighbor | 0 | 1 | 3 | 4 | 2 |

The [interactive replay](overlap.html) shows actual instructions,
their translations and where using the raw numbers fails.

## What was predicted

For five ports there are 320 nonreversing four-step routes. Test
all 40,960 pairs whose first exits differ. Use the inferred table at
each departure and compare alternating sums. The baseline knows the
same center relations and assumes every station uses the center's
numbering. Neither predictor uses the scored pair's reply. These are
withheld comparisons, not disjoint territory. The training neighborhoods
overlap and can reveal component paths and indirect equalities.

| Independently shuffled control | Rank | Maps checked | True meetings | Errors using raw ports | Errors aligned |
|---|---:|---:|---:|---:|---:|
| Two-layer 2D | 2 | 38 | 1,102 | 2,987 | 0 |
| Two-layer 3D | 3 | 55 | 506 | 1,537 | 0 |
| Two-layer 4D | 4 | 76 | 210 | 999 | 0 |
| Renamed 3D from 012 | 3 | 55 | 506 | 1,545 | 0 |
| 3D with shorter period | 3 | 55 | 506 | 1,724 | 0 |

All five passed with their original labels too. In the previously
renamed case the raw baseline missed 640 comparisons even before
the fresh shuffles. On the other four original labelings it already
scored perfectly. Always guessing different destinations would miss
506 times on the 3D case. Alignment improves prediction where the
translation convention is missing. The five rows include related
controls and are not five independent discoveries of geometry.

### A separate check farther out

Use only the first fit at the marker to predict volumes. Start with
the zero displacement. At each step form all sₐ minus the current
vectors, merging duplicates. Exact-length sets at consecutive steps
cover the two parities of the whole ball, since backtracking pads
a path by two. Compare the sum of their sizes to an independent
breadth-first search. The latter sees the graph and is never fed
back to the observer.

| Supplied rule | Radius 4 | Radius 5 | Radius 6 | Radius 7, audit only |
|---|---:|---:|---:|---:|
| Two-layer 2D | 66 | 102 | 146 | 198 |
| Two-layer 3D, either naming | 113 | 202 | 330 | 503 |
| Two-layer 4D | 186 | 386 | 726 | 1,251 |
| 3D with shorter period | 113 | 202 | 330 | 502 |

All predictions through six were exact. The two cubic controls wrap
one direction after 17 or 7 cells. At seven hops the shorter period
identifies two routes that remain separate in the longer network.
The shorter network therefore has one fewer place. This is a concrete
limit on what perfect local agreement implies.

There is also an infinite counterexample. Compare the two-layer
three-axis construction with all axes infinite to one with a single
axis wrapped at period L. For any bounded observation budget, choose
L larger than twice the longest excursion, including reverse checks.
Every observed step and shared destination lifts consistently. The
volume powers at arbitrarily large distances are three and two,
since each coordinate move costs at most two hops and the wrapped
direction has bounded range. No finite exact local fit singles out
a global dimension in this family.

### No layout supplied

We used all 12 anonymous networks from 012 plus three new ones.
Each has 196,608 stations. For V(r) distinct sites through radius r,
the independent auditor computed log₂[V(2r)/V(r)]. Cubic growth would
give three. The frozen test requires both values within 0.25 of three.

| Family, medians over five networks | 8→16 | 16→32 | Unique flat fits |
|---|---:|---:|---:|
| Anonymous three-port | 7.340 | 0.664 | 0/5 |
| Anonymous four-port | 3.948 | 0.000 | 0/5 |
| Forced squares | 5.880 | 0.000 | 0/5 |

Every anonymous case had zero admissible assignments in the first
patch, under both labelings. None passed the two growth thresholds.
Expansion followed by finite saturation is visible in the counts.
The three older periodic controls with internal rings also rejected
the model. The older 3D control gave **3.055 and 2.999** on the growth
test. Conversely, the two-layer 3D control gave **2.852 and 0.900**
as its finite volume saturated. No panel passed both requirements.
A rejection of this model cannot exclude physical three-dimensionality.

## Full cost

The [simulation](overlap.py) counts a serial observer carrying its
computer and returning the record home. It assumes deterministic links,
perfect detectors, a portable persistent token, local arrival sensing
and the ability to force a reverse trip. It charges one hop per link,
with local operations and memory separate. No conversion to joules,
machine instructions or experimental hardware speed is implied.

For a radius-three patch let n₀=1 and nₖ=p(p−1)^(k−1) for k=1..3.
Let N be their sum and S the sum of (k+h)nₖ for a center h steps from
the marker. Cataloging the routes costs 2S hops. Comparing every pair
costs N(N−1)/2 sensor reads and 2(N−1)S hops including reversal. Each
patch therefore costs 2NS hops. The whole run adds four hops for
placement and retrieval, one drop, one pickup and a home check.

The four-step challenge adds 3,130 catalog hops for five ports, then
40,960 reads and 655,360 hops. Repeated path prefixes are charged again.
The baseline predictor and the aligned predictor share those replies.

| One labeling | Patches | Reads | Total hops |
|---|---:|---:|---:|
| Three ports, rejected | 1 | 231 | 2,248 |
| Four ports, rejected | 1 | 1,378 | 14,420 |
| Two-layer 2D | 18 | 141,130 | 2,397,742 |
| Two-layer 3D, all versions | 22 | 163,390 | 2,819,198 |
| Two-layer 4D | 26 | 185,650 | 3,240,654 |

**One shuffled 3D run.** The initial fit costs 60,424 hops including
the anchor trip. All local fits cost 2,160,708 hops with recovery,
before scoring four-step predictions. There are 2,756 discovery
trips, 1,409,599 arrival symbols to log on outbound paths, 729,555
reverse-port checks and 163,390 marker reads, with one bit preparation,
update and reset per reply. There are 2,819,198 local port selections
and position updates. The solver inspected 2,640 back-link-compatible
row permutations and attempted 1,820 partial extensions. Only 22 full
linear fits survived. The five-port search can generate 120 permutations
per row before testing its back link. Each extension checks up to 20
overlap equalities. Each complete fit reduces at most 25 relations in
five columns and compares at most 26² ordered overlap entries. The
transport test composes 110 five-entry permutations and compares 22
sets of linear relations to the reference. Scoring can cache 320
four-step sums per predictor and compare 40,960 pairs per predictor.

**A direct alternative is cheaper for this fixed list.** If only
the answers to these 40,960 questions are wanted, ask them directly
for 658,494 hops with setup and recovery. The full experiment spends
more to learn and independently check a reusable rule. It demonstrates
no net speedup. With a recognizable home and checked ports, the same
remote comparisons could instead be made by appending the two-step
trip back to home and reversing that detour, four extra hops per
comparison in this construction. If the origin can be chosen freely,
home itself can serve as the marker.

**Memory and control.** These are packed implementation budgets for
the largest five-port cases. The actual simulator uses larger arrays.

* Three bits specify a port. A depth-two patch catalogs 497 step
  occurrences across 106 routes. Paired departure and arrival records
  cost 2,982 bits there. The full challenge catalog costs 9,390 bits.
  These can reuse the same buffer. Absolute route positions follow
  from enumeration by length and order. Log up to ten actual arrival
  ports for an interrogation, another 30 bits, then read them in
  reverse. Charge one write, reverse read and eventual clear per stored
  arrival. A movable token is extra physical state.
* A patch needs 106 seven-bit class indices and up to 26² three-bit
  even overlap counts plus 25 three-bit odd counts. Keeping the root
  classes and corresponding arrival ports takes another 1,060 bits.
  Storing 76 dense direction maps takes 1,140 bits plus their class
  indices. An uncompressed challenge reply log takes 40,960 bits.
  Streaming scores can replace it with counters. Use 22-bit hop and
  18-bit read counters per run, plus route and loop indices. The
  volume calculation through six can hold successive frontiers with
  up to 726 vectors of at most five components. The measured integer
  shift components have magnitude at most two, so five signed bits
  per component suffice through six steps, up to 18,150 bits of vector
  payload. Comparison tables, set indexing, exact rational elimination
  scratch and controller overhead depend on implementation. These
  itemized sizes are not a measured minimum or a total RAM bound.
* Route generation and search are deterministic. The shuffles and
  hidden graph search belong to the test harness. No sampling budget
  is used for estimation. This protocol does not address noisy links.

**Full panel.** Across 23 networks or controls with two labelings each,
the observer used 256 patches, 29,122 catalog trips, 1,672,038 marker
reads, 7,405,658 reverse-port checks and 28,589,380 hops. The solver
attempted 58,320 partial extensions and completed 220 linear fits.
The [independent audit](overlap_check.py) repeated the travel bill on
permuted station identities, added 1,001,640 hops for disabled-sensor
tests and checked every recovered direction against physical edges
hidden during fitting. Network generation, graph search and the
presentation are separate from the observer. A recorded host replay
of the panel required 2.38 seconds and 246,304 KiB peak resident
memory. The audit took 7.01 seconds and 360,072 KiB respectively.

## Where to go next

Keep the goal open. The observer can correct inconsistent port names
when a common direction system exists. The earlier ring control suggests
a harder test. Can it infer when the meaning of an exit also depends on
a small internal state, and predict new routes without being handed
that state or the number of spatial directions? Require an independent
growth prediction as well as agreement on route comparisons.
OFF-FRAME for a complexity crossing.
