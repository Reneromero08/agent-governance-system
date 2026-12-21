# What can an observer learn about combining directions?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B compose.py --verify && python3 -B compose_check.py && python3 -B compose_view.py
Research-Gate: diagnostic state discovery, route composition and growth

[Try the hidden switch](compose.html) · [Frozen plan](COMPOSE_PLAN.md) · [Predictions](compose.json) · [Audit](compose_audit.json) · [Prior alignment experiment](OVERLAP.md) · [Goal](GOAL.md)

**The observer discovered a hidden switch and learned exactly how to
operate it. It still overcounted the places nearby.** Knowing when
the rules change and knowing every way two paths can meet are
different achievements.

**Three spatial dimensions did not emerge.** None of 18 anonymous
networks sustained cubic growth. No tested presentation passed the
whole requirement of predicting the connections through ten hops,
the volumes through 32 and sustained cubic growth. The observer had
no coordinates, vector addition rule, prescribed commutations, count
of internal states or dimension. It did have deterministic reversible
ports, a marker and a hypothesis about when experience can transfer.

## The experiment in two trips

On the switch control, begin at the marker. Compare the route taking
exit 1 then 0 with the route taking exit 3 then 2. Now move through
exit 4 and repeat both trips from there. All links use the same
number on the reverse leg. Reading the signs alone gives no clue.

| Learned context | Do 1,0 and 3,2 meet? | After exits 0, 1, 2 or 3 | After exit 4 |
|---|---|---|---|
| A | Yes | A | B |
| B | No | B | A |

This table came from complete short trip records. The two example
routes were selected afterwards to explain the distinction. The
[solver](compose.py) received no instruction to inspect those routes
or privilege exit 4. The independent checker confirmed the example
at all 19,652 stations and the transition table on **98,260 directed
moves**. The one-context alternative cannot give both answers. Two
states are necessary and sufficient for this particular observable
under future moves. They do not specify the whole location.

Only the control generator uses two sheets, two layers per sheet and
a periodic array of side 17. On one sheet, the four between-layer
shifts are zero, x, y and x+y. On the other they are zero, x, y and z.
Exit 4 switches sheets. At the first sheet the difference between
shifts 3 and 2 equals the difference between 1 and 0. On the second
it does not. This explains the witness independently of the fit.

Collapsing the two learned states to one led to a contradiction before
even producing the next neighborhood. Keeping them predicted **560
places at radius seven, versus 555 measured**. The next expansion
would have revised the previous table, so the run stopped there.
The first seven-hop map is a failed prediction.

## How the observer learns

1. Walk two links from home, place one token and stay in the field.
   To compare trips, follow the first and reverse the recorded second.
   Check the expected port at every reverse arrival and the marker
   at the end. Undo the entire test. [013](OVERLAP.md) shows why
   merely touching the marker can give a false positive.
2. Explore in breadth-first order, numbering each destination by
   its first shortest route in port order. To classify a new route,
   try existing representatives until one meets it or all fail.
   Record both ends of the link, so its return needs no new test.
   A table entry is a local class and a reverse port. No global
   station identity enters the learner.
3. Use the full two-step table as a candidate internal state. Explore
   every exit from the first example of each distinct table. A new
   short record starts another state. Record the destination state
   of each exit. Stop if a seventeenth state appears. This is a
   resource bound, not evidence of how many states exist.
4. Measure a six-step neighborhood around one example of each state.
   To forecast one more step, make a separate copy of the neighborhood
   predicted at each neighboring center. Attach each copy at the
   corresponding exit. Whenever two copies identify the same place,
   following the same local instruction from it must give the same
   destination and arrival port. Merge those destinations too. Repeat
   until no more equalities follow. Renumber the resulting table in
   discovery order and extend all states together.
5. Reject incompatible arrival ports, duplicate links, missing
   interior exits or any revision of an earlier table. Later tables
   are forecasts, so a revision can expose a previous overestimate.
   We preserved those misses. No test result was used to refit.

This learns concrete answers to which sequences of exits agree. It
does not select a mathematical operation from a list. The important
assumptions are that identical short records can stand in for one
another and that forced mergers are enough. If a distant loop closes
without leaving evidence in the measured patches, the learner keeps
two copies of a place. Conversely, treating distinct places as the
same kind of context may force an invalid merger. A short signature
is a candidate for a predictive state, never a certificate of one.

## Predicting unseen connections

The panel includes all 23 presentations from 013, three more anonymous
networks, the switch, then four additional locally shuffled versions.
There are 31 runs, including related controls. The fresh seeds,
measurement limits and exclusion rules are in the [plan](COMPOSE_PLAN.md).

The auditor compared each predicted table with a direct graph search.
Exact means every interior exit leads to the correct route class and
returns through the correct port. The query set is withheld as a whole.
A six-hop example reached via a prefix can overlap a farther ball.
In particular the switch example from exit 4 already reaches some
places seven hops from the marker. It never supplies the full
seven-hop table. The maximum discovery depth is recorded per case.

| Radius | Complete tables forecast | Exact tables | No forecast out of 31 |
|---:|---:|---:|---:|
| 7 | 19 | 10 | 12 |
| 8 | 16 | 8 | 15 |
| 9 | 15 | 3 | 16 |
| 10 | 15 | 2 | 16 |

Only the aligned two-layer 3D and 4D controls passed all four table
tests. The simple alternative of sending each unknown exit to its
own new place missed at least one of the four volume counts on
every run, even when restarted with the true preceding ball at each
step. An exact count alone would still be weaker than an exact table.

| Case | States seen | Predicted counts at 7, 8, 9, 10 | Actual counts |
|---|---:|---|---|
| Earlier periodic 3D | 1 | 307, then conflict | 299, 447, 638, 880 |
| Aligned two-layer 2D | 1 | 198, 258, 326, 402 | 198, 258, 322, 382 |
| Aligned two-layer 3D | 1 | 503, 729, 1,014, 1,366 | Same |
| Aligned two-layer 4D | 1 | 1,251, 2,031, 3,126, 4,626 | Same |
| Renamed 3D | 3 | Conflict before 7 | 503, 729, 1,014, 1,366 |
| Short period | 1 | 503, 729, 1,014, 1,366 | 502, 720, 979, 1,275 |
| Hidden switch | 2 | 560, then conflict | 555, 846, 1,228, 1,715 |

All four independent local shuffles reached the 17th signature and
stopped. Arbitrary naming can impersonate internal state. This is a
loss relative to 013's specialized alignment model on the shuffled
two-layer control. The learned approach also failed on the earlier
ring-based 3D example that motivated this test.

### Why some internal states cannot be recovered

A physical distinction is discoverable here only when some future
observation differs. In the earlier 3D control a cell has six internal
positions. Rotation of that six-cycle by two and reflection i ↦ 1−i
preserve both alternating edge colors and the opposite link. Each
symmetry permutes the three signed axes, possibly reversing signs.
Apply that signed permutation to the periodic array as well. External
links and their port numbers are then preserved. Together with cell
translations these symmetries take any station to any other.

Consequently every rooted experiment using only port words, their
reverse labels and equality of endpoints from that root has identical
answers at all six positions, even with unlimited radius. One relative
context is correct for that language. This does not forbid locating
a station relative to an independently retained landmark. It also
does not imply that six hops reveal every long relation.

### Why apparently perfect route accuracy misleads

In the 19 cases with a new table, the auditor generated 256 fresh
nonbacktracking walks per case, length twice the maximum discovery
depth plus five. Each word is longer than any training comparison's
outbound and reverse-test segment combined. Some revisit familiar
places. Using forecasts only through radius ten, a walk abstains if
it needs an unknown edge.

Of **4,864 attempts, 1,330 answered and 3,534 abstained**. All 1,330
answered walks met their predicted representative. Of these, 546
ended beyond the maximum discovery radius as verified on the graph.
A supplementary check of pairs of answered walks found 682 true
meetings and 114,813 true separations with zero errors. The cases
without a forecast never entered this subset. A model that duplicates
a few places can give a correct witness route to each copy yet miss
that the copies coincide. The exhaustive table tests caught precisely
the kind of failure this sample could miss.

## Did three emerge?

Let V(r) count distinct places through r hops. The observer's
dimension diagnostic is log₂[V(2r)/V(r)]. Cubic volume predicts
eightfold growth. A positive result required exact tables through
ten, correct volumes through 32 and both late slopes inside 3 ± 0.25.

| Case | Predicted 8→16 | Predicted 16→32 | Measured 8→16 | Measured 16→32 |
|---|---:|---:|---:|---:|
| Two-layer 3D | 2.852 | 2.929 | 2.852 | 0.900 |
| Short period | 2.852 | 2.929 | 2.318 | 0.172 |
| Earlier periodic 3D | Stopped | Stopped | 3.055 | 2.999 |

The first two give identical measured six-step examples and identical
forecasts of **40,097** places through 32. Actual counts are **9,826**
and **4,046**. Only the earlier periodic 3D control and its shuffled
presentation sustained the measured slopes. Neither forecast them.
All 18 anonymous networks, six each of three-port, four-port and
forced-square construction, failed the measured growth condition.
The additional shuffled anonymous case also failed.

This ambiguity extends beyond finite calibration networks. An infinite
three-axis version and a version with only the third axis periodic
can agree on every bounded training trip by placing the wrap farther
than twice the maximum excursion. Their eventual growth powers are
three and two. No choice of learning algorithm can distinguish them
from that identical record alone.

## What it cost

The units are serial link traversals, port symbols, binary readings
and local operations. The observer carries its memory, senses arrival
ports without error, and returns the marker and the results home. There
is no assumption about joules or processor time per move.

For a candidate route of length L, suppose q representatives were
compared before finding a match or exhausting the list. Let S be the
sum of the q representative lengths. Charge 2L for discovering and
retracing the candidate, then 2(qL+S) for the comparisons and their
reversals. Include q marker reads and S expected-port checks. Lengths
include travel from the fixed marker to the local center. Charge a
separate out-and-back trip for each nonempty starting prefix. Each
run adds four hops for placement and retrieval, one drop, one pickup
and a final home check. The probe remains with the marker between
queries. All trips, including failures and state-cap stops, count.

| Case | Learning reads | Learning hops | Direct hops for the full ten-hop table |
|---|---:|---:|---:|
| Earlier periodic 3D | 27,886 | 537,712 | 21,012,624 |
| Two-layer 3D | 109,574 | 2,099,548 | 64,142,724 |
| Two-layer 4D | 479,309 | 9,723,888 | 739,042,984 |
| Renamed 3D | 328,886 | 7,189,156 | 64,171,372 |
| Hidden switch | 295,315 | 6,523,058 | 101,962,988 |

**Across 31 presentations** the 273 neighborhood measurements cost
25,751 discovery trips, 9,083,492 readings and **196,968,728 hops**.
That entails 98,484,364 outbound arrival symbols to log, read back
and clear, 45,246,121 arrival comparisons, one port choice and index
update per hop, and one preparation, read and reset of the marker bit
per query. The 4,430 successful comparisons support the stored link
identifications. Only 3 runs reached the full forecast horizon.
Twelve hit size caps, four hit the state cap and twelve encountered
contradictions. Stopping early reduces cost and loses coverage.

The direct alternative runs the same first-representative search to
radius ten once. Its aggregate 32,829,309,594 reads and 1,231,313,911,400
hops are a computed reference cost, not executed travel or a lower
bound. Only the two full ten-hop successes delivered a comparable
table. For an individual pair of known trips, simply ask the marker
once, charging for route discovery if needed. There is no demonstrated
general speedup. The direct protocol can also substitute recognized
home for the marker by adding a checked round trip between the marker
location and home for each comparison.

### Computation and storage

* The signatures are ordered transition tables. Store a destination
  index and return port per entry, plus a missing-entry code. At five
  ports and radius two there are at most 26 sites. A fixed array with
  eight bits per entry takes at most 1,040 bits per signature plus
  length metadata. Sixteen contexts need at most 80 four-bit next-state
  entries, with a separate overflow flag. Each new signature needs
  exact comparison against earlier signatures or an equivalent indexed
  lookup. The largest actual census had 1,457 sites and 8,020 route
  symbols. A simple uncompressed paired list at three bits per port
  needs at most 48,120 bits for those routes plus indexing. A
  representative table can instead store predecessor and port.
* The synchronous extrapolator copied 7,162,026 rows across the
  main runs, processed 18,216,321 pending identifications and made
  4,762,606 unions. Each union examines p ports, plus representative
  lookup and renumbering. Collapsing the multi-context models to one
  for the control added 4,038 copies, 14,030 queue removals and 3,754
  unions. The largest individual join had 219,066 rows and the largest
  pending list had 82,811 pairs. At 32 bits per entry, five stored
  links and a parent per row take 5,257,584 bytes for that join.
  The pending list can add 662,488 bytes. Input and output tables,
  canonical renumbering, route indices, working registers and runtime
  overhead are additional. These are component sizes, not a minimum
  or a total memory bound.
* On this host the [forecast replay](compose.py) took 18.92 seconds
  and 209,976 KiB peak resident memory. The [separate audit](compose_check.py)
  took 27.58 seconds and 227,896 KiB. These timings include graph
  generation and simulator data. They are not physical travel times.

### Verification and what was simulated

The fast simulator finds the index of the first matching representative
by endpoint lookup, charges the serial prefix of comparisons above
and supplies only the resulting local table to the learner. The
hidden lookup is **not** an operation available to the observer.
The auditor reconstructed every measured table by independent graph
search, repeated acquisition under a station permutation and explicitly
walked the paired-port comparisons for all two-step censuses and the
entire switch run. That literal subset used 335,002 comparisons and
7,022,462 hops with its own placements. A disabled detector rejected
a known positive route in every case. Independent searches and label
permutations are validation work, outside the primary observer bill.

The additional long-route checks use the marker before recovery.
There were 241,448 more travel slots including failed lookups, 1,330
reads and 7,381 return checks. Comparing all answered pairs adds
115,495 readings and 7,876,460 modeled hops after reusing their
recorded routes. These pair results were scored from hidden endpoints.
The test harness supplies the random challenges. Forecasting itself
is deterministic. Generating the challenges locally would require a
uniform p-way first choice and a (p−1)-way choice for each remaining
step, plus storage or replay of the resulting words.

## Research decision

Keep the goal open. Stop extrapolating by repeating the same radius
and assuming all missing joins stay separate. A sharper question is
whether the observer can identify which of two incompatible predicted
maps is still possible, choose one route pair on which they disagree
and use the answer to repair the map. Require a fresh prediction
outside the corrected region and charge the cost of finding that
comparison. OFF-FRAME for a complexity crossing.
