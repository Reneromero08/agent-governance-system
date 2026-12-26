# From letter supports to a directed graph

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

This is the proof and audit for the [cycle experiment](README.md).
The original [protocol](PROTOCOL.md) fixed the graph family, two cost
predictions, size range and calibration control. The extremal analysis
below followed inspection of the results.

## Realizing the entire graph on a binary tree

Write n for the first power of two at least 4r, with r >= 3. Each
wiring is a permutation of n names onto the addresses 0 through n-1.
The two settings at an observer's own address produce distinct private
letters of frequency 1. Two different addresses first differing at
binary level d, counted from the low bit starting at 1, give the same
external letter for either setting. Here d is the bit length of their
XOR, so their smallest common binary interval has size 2^d. There are
2^(d-1) families in the opposite half of that interval. The external
letter therefore has frequency 2^d. Normalize the private letters to
0,1 by local order and the external letters to d+1 by count.

Give each vertex i of a loopless directed graph two names A_i and B_i.
At B_i the query about A_j tests frequency **2 or 8**. It costs one
reliable calibration bit. Require yes on the diagonal and no for
each absent off-diagonal arrow i -> j. Omit every present arrow.
The transpose records the same comparisons at the A observers. No
other comparisons constrain the wiring.

We need only two sorts of witness letters. Call the one of frequency
8 the near letter, and the one of frequency n the root letter. An
overlap compares supports across wirings. Its two occurrences can be
in different compatible wirings.

Divide the addresses into aligned groups of eight. In each such group,
the ordinary pairs of addresses (A_i, B_i) can occupy (0,1) and (2,3)
relative to its start. The partners have frequency 2. Across those two
pairs the frequency is 4, and across groups it is at least 16. There
are n/4 >= r available pairs. Thus even the graph with no arrows has
a legal wiring. The following changes give a small witness library.

| Placement for two indices i,j | (A_i,B_i) | (A_j,B_j) | Purpose |
| --- | --- | --- | --- |
| Opposite halves | (0,1) | (n/2,n/2+1) | Root for every comparison across these indices |
| Crossed in the first eight | (0,6) | (4,2) | Near for both partner pairs and for A_i,A_j and B_i,B_j |
| If i -> j is omitted from calibration | (0,4) | (2,3) | Near for B_i,A_j while B_j,A_i stays at frequency 4 |

In the crossed row both off-diagonal comparisons have frequency 4.
In the last two rows put the other r-2 pairs into ordinary slots
outside the first eight. They fit because n/4-2 >= r-2. Every tested
comparison keeps its prescribed answer. This also shows why an
omission really can give either answer. The ordinary row gives no
and the last row gives yes.

Every unnamed family can permute among the remaining addresses. In
an ordinary layout, each occupied group has all four addresses in
its second half available. Hence every named family can see any
unnamed family at both near and root. Two distinct unnamed families
can also be placed across the root. The code uses cyclic shifts of
the sorted unused addresses. This suffices for the latter claim
because a nonconstant contiguous two-color split on a circle has
no nonzero rotation preserving it.

## Why the inventory is forced

Call 2f+1 copies low stock. The [prior analysis](../../phase/calibration_stock/Inventory.lean)
gives three tools, valid for arbitrary adaptive binary predicates.

* Every family needs at least low stock. Only its own copies can
  distinguish its two settings.
* Two low families require a third observer whose external supports
  for them are disjoint. This holds even for S.
* A set of at least two low families rules out E if, at each observer,
  one other member of the set has a support meeting the support of
  every member except the observer. The choice of that member can
  depend on the observer. This is `Inventory.Linked`.

For the last claim, at a live history the same transcript forces
the next test to be constant across the possible letters of each
surviving external family. Overlap then forces a single common reply
on that set. An adversary follows the common reply. Even the family
whose own copy was spent retains a possible setting. More precisely
the sum of remaining fault allowances plus one for each live private
setting stays greater than the number of its remaining copies.
`Action.preserve` and `Inventory.obstruction` implement this induction.
A terminal answer would have to name two families.

**Outside pairs.** Consider two families across A and B, or a pair
involving an unnamed family. Every third observer sees the root
letter from both, unless it is the partner of one of them. That
partner sees the near letter from both. Consequently two low families
must be on the same side. A singleton anywhere can save at most one.

**Within a side.** For a pair A_i,A_j a missing arrow i -> j makes
B_i a definite separator, and similarly in reverse. Reciprocal arrows
give near overlap at both partners. Everywhere else both families
can produce the root letter. This proves the S restriction.

**Cycles.** Consider any set of at least two A families in which each
vertex has an outgoing arrow to a member. At B_i for i in the set,
choose an outgoing neighbor j in the set. A_j overlaps A_i at near
and every other member at root. At every remaining observer all
external members can produce root. This proves the linked obstruction
and excludes the entire set at low stock under E. A directed cycle
is such a set. Conversely, following outgoing arrows in a nonempty
finite set without a sink eventually repeats a vertex, giving a cycle.

The B argument uses the transposed graph, with the same cycles in
reverse. If a maximum admissible subset has k members, at most k
families can stay at low stock anywhere. All others need at least
2f+2 copies. This gives the global lower bound n(2f+2)-k. It allows
high stock to be concentrated or distributed in any way.

## Why the bound is attainable

First handle f = 0. Give one copy to each member of a proposed low
set on side A. Give two to each other family. Use one copy at each
of the latter to ask about membership via the private letters. On
yes, its second copy distinguishes the setting and the search ends.
Otherwise at least one copy of every observer remains after this stage.

Under S, if two or more low candidates remain, choose a missing arrow
i -> j between survivors. Ask B_i about frequency 2 or 8. A yes rules
out A_j. A no rules out A_i. Under either reply the remaining set
contains no pair that B_i could definitely distinguish. On a no,
i has left. On a yes, all other survivors are outgoing neighbors of
i. Consequently any missing arrow among survivors still has its
observer available. This proves termination without reusing a copy,
even when every untested answer varies on each reply.

Under E, choose a sink i of the surviving directed graph. It has
no outgoing arrows to other survivors. At B_i a yes now means exactly
A_i. Either branch preserves acyclicity. This makes every answer a
function of the target alone. On reaching a single family its remaining
copy distinguishes the private setting. The same proof works on B.

**Adding arbitrary faults.** Prepend f complete rounds of private
markers. Each family spends two extra copies per round, one per
setting. A positive answer votes for that label. A label with strictly
more than half of all positive votes wins, even if only a few markers
were positive. If no such label exists, run the zero-fault plan.

For the true label the difference between its votes and all other
votes starts at f in the honest record. Each corrupted marker lowers
this difference by exactly one. It stays nonnegative, so a strict
winner is always correct. With no strict winner all f corruptions
must already have occurred. Every marker answer depends only on
the label and the assigned error, so identical transcripts are
preserved. For f = 1 this agrees on all reachable records with the
one-hot check in [the replay](../../phase/calibration_stock/replay_stock.py).

**One extra answer on a ring.** For 0 -> 1 -> ... -> r-1 -> 0, the
only directed cycle uses every vertex. Asking about B0,A1 and getting
no deletes that arrow. With yes, start deployment after screening
by asking B0. It separates {A0,A1} from every other candidate.
B1 distinguishes those two. The rest form a path on indices 2 through
r-1 and can be peeled starting at r-1. On side B use A1 first and
reverse the order. All these claims include r = 3. Both calibration
answers are attainable by the address witnesses above. The comparison
concerns retaining a fixed placement, without reoptimizing after
the extra answer.

## How large can the gap be?

Here is an independent extremal check. Write s for the S saving and
e for the E saving. In a set of s vertices with no reciprocal arrows,
orient any missing pairs arbitrarily to get a tournament, meaning
one arrow per pair. An acyclic subset in this tournament was already
acyclic before completion.

Any tournament on at least 2^(k-1) vertices contains k vertices in
a linear order with all arrows pointing forward. For k = 1 this is
immediate. For larger k, pick a vertex. At least 2^(k-2) others are
on the same side of it, either all pointing in or all pointing out.
Order k-1 of them by induction and put the chosen vertex at the
appropriate end. Thus

    e >= 1 + floor(log2(s))
    s - e <= s - 1 - floor(log2(s)) <= r - 1 - floor(log2(r)).

The last function is nondecreasing. At r = 7 and 11 the upper bounds
are 4 and 7. Both are attained by the registered squares rule.

* At 7 the nonzero squares are 1,2,4. The order 4,5,6 works. A
  four-vertex acyclic set would have a sink receiving three arrows.
  Translate the sink to 0, which preserves differences. Its three
  possible predecessors 3,5,6 form the directed cycle 3 -> 5 -> 6 -> 3.
* At 11 the squares are 1,3,4,5,9. The order 6,9,7,10 works. A
  five-vertex acyclic set would need four predecessors of a sink.
  Translate that sink to 0. The predecessor set is {2,6,7,8,10}.
  Every choice of four contains at least one of the directed cycles
  (2,7,8), (2,6,10) or (6,7,8), each read cyclically. This rules out
  five and proves e = 4 independently of enumeration.

There is also an asymptotic consequence. Choose every arrow of a
tournament uniformly and independently. A prescribed ordered list of
k distinct vertices points forward with probability 2^(-k(k-1)/2).
There are at most r^k lists. For k > 2 log2(r) + 1 their expected
successful count is less than one, so some tournament has no such
list. Taking k = floor(2 log2(r)) + 2 proves the existence of a gap
of at least r - floor(2 log2(r)) - 1. An ordered tournament has gap
zero at precisely the same calibration count and the same separable
pairs. This is an existence argument. Our calibration cost for these
tournaments is r(r+1)/2 reliable answers.

## What was checked where

* [Cycles.lean](Cycles.lean) proves `bill` from the two side witnesses,
  the outside conflicts and a combinatorial upper bound on admissible
  size. `criterion` is an equivalence for a specified nonempty low set
  on one side, at every fault budget. `reliable` and `hidden` identify
  its graph conditions. `protect` works for any zero-fault controller
  with the stated private letters. [FormalGen](proof.py) checks the
  combined source and the dependencies of every declaration using Lean
  4.35.0. Only propext, Classical.choice and Quot.sound are permitted.
* [Octets](octets.py) builds legal address permutations. Each uses
  fresh local letter names carried through the catalytic tape, then
  normalized by counts. `check_letters` tests the sufficient support
  facts for the Lean premises. The witness union underestimates the
  full supports. The upper envelope allows every letter consistent
  with each individual answer. Neither step requires that omissions
  be jointly independent in a real wiring.
* [Survey](cycle_survey.py) checks graph acyclicity by depth-first
  search. Independently it checks every subset of each side for a
  linked obstruction or an already blocked subset, and compares the
  inside and outside separator graphs. At 3 and 4 it replays every
  predicted feasible placement, using one E policy for both jobs
  when possible. Larger examples replay optimal placements, ring
  deletions and both additional calibration answers. The search
  itself never supplies a negative certificate.
* [Routing](cycle_routing.py) builds the programs using only the outer
  constraints. The prior independent interpreter traverses every
  reachable branch, checks copy counts, private answers, and path
  uniqueness for E, then checks all target and single-fault assignments.
  This counts paths through an envelope. It does not count distinct
  wirings or statistical trials. The program format limits the replay
  to n <= 64. The mathematical construction has no such limit.
* The witness permutations, graph maxima, extremal argument and mapping
  from the Python data to the Lean premises are outside the kernel.
  [Results](results.json) includes the source and program hashes, the
  tape receipt and per-case summaries. No policy comparison here
  optimizes reply depth.

carrier: catalytic_tape
geometry: directed ambiguity between families and the cost of identical transcripts
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
