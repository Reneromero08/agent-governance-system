# Which edits leave a route unchanged?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B route.py --verify && python3 -B route_check.py && python3 -B route_view.py
Research-Gate: diagnostic fixed marker and unseen endpoint comparisons

[Try the swaps](route.html) · [Frozen plan](EDIT_ROUTE_PLAN.md) · [Comparisons](route.json) · [Independent checks](route_audit.json) · [Previous experiment](MARK.md) · [Goal](GOAL.md)

**One fixed marker recovers a neighborhood without a map.** Comparing
short routes identified every distinct place through five hops in all
19 tests. Three spatial dimensions did not emerge on any of the 12
anonymous networks. A tempting answer of three on four of them failed
even the first tests of whether predicted paths actually met.

The revealing intervention was changing the local names of the ports
on a known 3D network. The proposed dimension changed from three to
two. The count of places at every radius stayed identical. The decoder
rightly rejected its second proposal. This separates what the observer
can establish from what a particular coordinate system suggests.

## A one-bit test for the same place

As in [011](MARK.md), each station has one link of each color. Taking
the same color twice reverses the move. Each individual move is a
permutation. The observer has no station names or coordinates. Ports
are distinguishable and repeatable, a substantive assumption about
access. This is a deterministic classical experiment.

1. Walk ports 0 then 1 from home. Drop the only marker and keep it
   fixed. The observer and its working memory stay in the field.
2. To compare two words u and v, follow u, then the reverse of v.
   Sense the marker once. Undo the entire insertion even on a miss.
3. At the end collect the marker and walk 1 then 0 to return home
   with the record.

The sensor fires exactly when u and v reach the same station. Applying
v in the forward direction to both sides proves this equivalence. A
common suffix can also be appended to either route without affecting
equality. For an edit farther away, walk a common prefix C and test
C u reverse(v) reverse(C). The marker never moves.

The simplest example swaps two two-step blocks. Compare **01 02** to
**02 01**. On the five-port 3D control these meet. On its renamed
version they miss. All 120 nontrivial swaps worked in the original,
63 in the renamed version. The two versions still have exactly 202
distinct places within five steps. A particular port string can mean
different physical turns after the rename.

### The part that is independent of any coordinate model

Enumerate all words of length at most five without adjacent repeats.
Immediate reversals add no destinations. Group words by the equality
test above. Each group counts once, at the shortest length in it.
This reconstructs graph distance from the marker to every observed
class. For every class at distance at most four, append each port to
a shortest word and cancel any immediate reversal. Its class identifies
the neighbor. Thus the tests determine all edges touching the interior,
including how those edges join the boundary. Edges between boundary
sites may require another step. This argument holds at arbitrary
finite radius for these reversible port actions.

[An independent search](route_check.py) used the hidden networks to
check every endpoint class, all farther comparisons and every ball
count. The learner never read those networks. All results survived a
random permutation of station identities. Disabling the sensor killed
even identical-word hits. Every inserted loop was undone and the
two-step placement was checked in reverse.

## Could the observer discover a flat geometry?

The [candidate model](route.py) assumes that a port contributes a
fixed displacement on one layer and its negative on the next. This
assumption is deliberately vulnerable. Give each color a formal unit
vector and form the alternating sum along a word. Keep the word's
parity. For example 012 gives e₀ − e₁ + e₂. If two same-parity words
meet, their difference must vanish in this model.

Learn the rational span of those differences for words up to length
three. All differences have coordinate sum zero. The space of possible
even displacements has p−1 dimensions before any constraints, where p
is the number of ports. Subtract the rank of the learned differences.
Two words are predicted to meet if their parities agree and their
difference lies in the span. Rational reduction can merge displacements
distinguished by discrete periodicity. Different parity at the same
endpoint also falsifies the hypothesis.

This gives a **candidate rank**. A single wrong answer rejects it. The
tests include all training comparisons, every pair involving a word of
length four or five, the resulting volume counts and 16 independent
twelve-step prefixes followed by every pair of distinct reduced
three-step words. The prefixes use seed 282120 in panel order. The
two holdouts challenge longer words and transport of a rule to another
location. Some prefix endpoints can repeat. This is exhaustive testing
within the specified word sets, without assuming independent errors.

| Environment | Candidate rank | Measured places through 5 | Predicted | Wrong longer pairs | Wrong after prefixes |
|---|---:|---:|---:|---:|---:|
| Anonymous, 3 ports × 4 | 2 | 94 | 46 | 60 | 48 |
| Anonymous, 4 ports × 4 | 3 | 483–485 | 147 | 792–794 | 192 |
| Forced squares × 4 | 1 | 237 | 11 | 13,226 | 2,208 |
| Earlier periodic 2D | 1 | 59 | 11 | 16,893 | 2,352 |
| Earlier periodic 3D | 1 | 112 | 11 | 14,061 | 2,256 |
| Earlier periodic 4D | 1 | 173 | 11 | 15,801 | 2,560 |
| Two-layer 2D | 2 | 102 | 102 | 0 | 0 |
| Two-layer 3D | 3 | 202 | 202 | 0 | 0 |
| Two-layer 4D | 4 | 386 | 386 | 0 | 0 |
| Same two-layer 3D, ports renamed | 2 | 202 | 46 | 43,224 | 3,296 |

Each anonymous row reports per-network values or ranges. Longer-pair
totals are 4,140, 115,992 and 1,448,800 for three, four and five ports.
Farther totals are 1,056, 10,080 and 50,560. The [ledger](route.json)
separates false meetings (fp) from missed meetings (fn). The three
two-layer controls alone passed every check. On their longer pairs
the simple rule that different reduced routes always differ misses
24,132, 11,368 and 4,560 true meetings respectively. On anonymous
four-port networks it misses only zero to two. There, predicting
three dimensions actually makes the forecast worse.

**Where the tempting three came from.** The four anonymous four-port
networks gave zero equalities among distinct training words. The
model therefore kept its maximum rank, four minus one. It falsely
predicted 12 meetings in training alone on each network. Even a
shorter edit can reject it. None of the 36 distinct four-step block
swaps per network succeeded. The model assumes all even displacements
commute. That assumption is the source of the spurious answer.

### What was supplied to the controls

The first 15 networks come from [011's generator](marked.py). Its
anonymous families have 196,608 sites each and no supplied spatial
layout. The periodic controls have a small internal ring in each cell.
Their directions depend on the internal state. Even the known 3D
example defeats the fixed-displacement model.

The three new controls have five ports irrespective of dimension.
Each port adds a shift going from layer A to B and subtracts it
returning from B to A. The first shift is zero and the next d shifts
are the coordinate basis. Complete the list with two negative basis
vectors in 2D or the sum of the first two in 3D. Periods are 17. Any
short word comparison here fits inside one period of relative
displacement. Coordinates are supplied only to the simulator. These
controls explicitly implement the model's transport law.

In the 3D control the extra shift supplies one independent relation.
The observer correctly discovers it. For the intervention we exchanged
colors 0 and 1 on their alternating cycle through the marker, then
globally renamed those colors to retain the same physical placement
route 01. Every station kept precisely the same neighbors. The new
labeling still gives perfect matchings. A single global displacement
per port no longer works. The number of true longer coincidences
remains 11,368. Which particular routes meet has changed.

## Independent growth test

The graph auditor could see beyond the measured neighborhood. These
are validation data only. Let V(r) count sites at distance at most r
and report log₂[V(2r)/V(r)]. For cubic growth the ratio should approach
eight over a range before finite size dominates.

| Family | 4→8 | 8→16 | 16→32 |
|---|---:|---:|---:|
| Anonymous, 3 ports | 4.058 | 7.340 | 0.664 |
| Anonymous, 4 ports | 6.302 | 3.952 | 0.000 |
| Forced squares | 5.102 | 5.883 | 0.000 |
| Earlier periodic 3D | 2.873 | 3.055 | 2.999 |

The first three rows are medians over four networks each. None of
the twelve met both late thresholds of 3 ± 0.25. Fast expansion
followed by saturation explains why a single scale can mislead.
The earlier 3D control passes the volume check despite failing the
port model. Finite tori also saturate, including the smaller new
controls. Their dimension labels describe the supplied construction.

## Cost at the observer

We count a link traversal as one hop. Sensing, local computation,
memory and random choices are accounted for separately. The observer
carries the computer and result home. There are no free remote calls.
The model assumes perfect links, persistent labels, a reliable token
and no charge specified in joules for moving the computer.

For p ports there are p(p−1)^(k−1) reduced words at positive length k.
Let N include the empty word through length five, S sum their lengths
and M count words of length three. Each unordered pair costs one read
and 2(|u|+|v|) hops including retracing. Each farther test costs
2(12+3+3+12) = 60 hops. The full totals are

    Q = N(N−1)/2 + 16 M(M−1)/2
    H = 4 + 2(N−1)S + 60 × 16 M(M−1)/2.

The four hops cover placement and retrieval. Add one marker drop,
one pickup, one final home check, Q sensor reads and Q reply-bit
preparations and resets. Each hop consumes one port instruction and
a route index update. The 900 swaps are a subset of the comparisons.
Separately, one block swap with setup and retrieval costs 20 hops.

| Ports | Words | Training only, hops | Local census, hops | Full reads Q | Full hops H |
|---|---:|---:|---:|---:|---:|
| 3 | 94 | 2,146 | 71,986 | 5,427 | 135,346 |
| 4 | 485 | 14,148 | 2,117,988 | 127,450 | 2,722,788 |
| 5 | 1,706 | 59,854 | 27,160,654 | 1,504,925 | 30,194,254 |

Each hop column includes setup and retrieval once. Across all 19 full
surveys the cost is **7,443,358 reads and 151,269,068 hops**. A
permutation replay repeats that bill for validation. The graph audit
and sensor checks are additional simulator tests.

**Cheaper alternatives.** For local counts, compare each word with
the first word of each existing class and stop at its first hit.
The [independent tally](route_audit.json) charges actual lengths. On
the five-port 3D control this needs 129,987 reads and 2,104,342 hops
versus 1,454,365 reads and 27,160,654 hops for the full local census.
It can infer all other equalities by transitivity. On an anonymous
four-port case with no collisions it saves nothing. These figures
exclude the farther challenges in both arms. For a preselected
pairwise test there is no reason to enumerate the entire census.

Home itself is a reference. To test the **same remote neighborhood**
without a marker, follow the insertion, walk 1 then 0, test for home,
then walk 0 then 1 and undo the insertion. This direct construction
uses Q home reads and H+4Q hops, or 3,232,588 on a four-port network.
Cancellations could shorten either program. If any anchor is acceptable,
start at home and omit the marker entirely, saving the original four
setup hops. The token selects a remote origin. It does not confer a
general computational advantage over recognition of home.

**Storage and arithmetic.** One implementation can stream pairs in
the recorded order, regenerate the words or store their symbols, and
retain one earliest matching word index for each word. For five ports
a packed word list costs 7,965 × 3 = 23,895 bits plus length offsets
if not derived from enumeration. The class table costs 1,706 × 11 =
18,766 bits. All 16 prefixes cost 576 bits. A forward insertion fits
in 90 bits and can be indexed backwards. Add two 11-bit word indices,
a five-bit step index, one reply bit, one portable marker and loop
and score counters. Storing every raw answer instead would require
Q bits. The ledger stores classes and farther hit indices. Returning
just six local counts needs six 11-bit integers in the largest case.

Training uses the first 231, 1,378 or 5,565 pair answers. For each
same-parity hit subtract two p-component integer vectors. Deduplicate
the differences and row-reduce over the rationals. At most ten
distinct nonzero rows occurred, with at most five columns. Stored
transforms have at most 25 entries, each in {−1,0,1} in these runs.
For five ports, computing all word signatures needs 7,965 signed
increments. Dense projection costs at most 42,650 integer products
and 34,120 additions. A projected component fits in four signed bits
here. Cache up to five components plus parity per word, or recompute
on demand. Predicting each answer costs up to six component checks,
one comparison to the observed bit and a counter update. The measured
and predicted class tables can be formed during the all-pairs loop
by retaining the smallest matching index for each word. Use 21 bits
per read counter and 25 per hop counter in the largest panel. The
prefix sampler draws 16 first ports and 176 choices excluding the
previous port. Rejection from fair bits costs b × 2^b / n expected
bits per uniform n-way choice, b = ceil(log₂ n). All other routes
are deterministic. These are logical resource counts. Controller,
random-generator and exact-elimination scratch depend on implementation.

The [simulator](route.py) batches independent comparisons with NumPy
and uses exact rational nullspaces. On this host a replay took 1.96 s
and 153,356 KiB peak resident memory. The independent checks took
3.66 s and 162,276 KiB. These are host measurements, separate from
the serial observer bill.

## What even perfect local answers leave open

Take the two-layer cubic rule on an infinite array. Compare it with
the same rule after wrapping only the last coordinate with period L.
Every compared endpoint lies within 15 steps of the marker. For
L > 30 two lifted endpoints in that range cannot differ by a nonzero
multiple of L. Every comparison agrees, including all the farther
prefixes. The first array has cubic large-radius growth and the
second quadratic, since each coordinate move takes at most two
steps and the last coordinate of the second array has bounded range.
The same argument works at any finite radius by increasing L.

**Keep the goal open.** The invariant object recovered here is the
network of route classes and their adjacencies. The next question is
whether the observer can align local port conventions from overlaps
between neighborhoods and predict unseen meetings after renaming.
The unchanged volume counts provide an independent check. Stop
treating an unconstrained coordinate rank as positive evidence.
OFF-FRAME for a complexity crossing.
