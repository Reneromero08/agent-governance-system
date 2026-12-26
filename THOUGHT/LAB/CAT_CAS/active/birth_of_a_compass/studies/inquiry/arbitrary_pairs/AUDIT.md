# Audit of the exact-frequency lower bound

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

[Report](README.md) - [Protocol](PROTOCOL.md) - [Prior setup](../probing_cycles/AUDIT.md)

## Quantifiers

The original record has r low families A_i, r partners B_i and
n-2r free families. Use (r,n) = (7,32) or (11,64). Each family occupies
one distinct leaf of a perfect binary tree. For different families
an observer can distinguish the size of the smallest binary interval
covering their leaves. This is the frequency of that letter. The
two settings of a target differ only at the target's own family.
Private symbols and frequency labels can be fixed consistently over
all witnesses. The lower bound only needs a subset of wirings.

At B_i the record says that A_i gives frequency 2 or 8. For distinct
indices it says neither, except that cell (i,j) was omitted if
j-i is a nonzero square modulo r. Write i -> j for these omissions.
They form a tournament. The other orientation is isomorphic by
negating the indices. The [replay](experiment.py) finds a labeling
of each shuffled input from the record.

Each extra measurement reports one frequency between two distinct
families. It can involve any low or high family, including the free
ones. Calibration is adaptive and has no errors. Each deployment
question is a binary predicate on one local letter. It spends a copy
and the answer may be inverted. Up to f inversions must be tolerated.
The stock is 2f+1 at A_i, 2f+2 elsewhere. The public calibration
transcript can vary. Once fixed, deployment has to identify the
target and its setting with identical transcripts across all
surviving wirings for each target and fault pattern.

To rule out a worst-case budget b = r-2, it suffices to produce
one possible path against every policy of that depth. The answer
may depend on all past questions. It must be fixed before the next
one. At every prefix, including early stopping, we exhibit legal
wirings on which deployment would fail. One common wiring must
explain an entire calibration record. Distinct wirings compatible
with that same record can witness different deployment overlaps.

## A cycle suffices

For an observer p, say that i and j overlap if some possible letter
for A_i is also possible for A_j. Take a simple directed cycle on
low indices. For each consecutive i -> j require overlap at every p
except A_i, A_j and B_j. In particular this includes B_i. This is
`Exact.Circuit.link`.

* At A_k on the cycle remove k from consideration. The remaining
  path is connected.
* At B_k on the cycle only the incoming edge to k is exempt. The
  outgoing edge connects k to everyone else along the path.
* Any remaining observer has the full cycle.

Thus any binary coloring constant on the required overlaps has a
common value outside the observer itself. This is the weaker
hypothesis `Exact.Connected`. No common central index is needed.

Why does this block an arbitrary adaptive deployment? Give each
setting f+1 lives and debit one when the adversary contradicts its
honest answer. For every index in the cycle, keep its remaining
copies strictly below the sum of the two lives in a reference
wiring. The inequality holds at entry and implies at least one live
setting. Transcript equality forces each external test to be
constant across all possible letters for that setting, including
in other wirings. Connectedness gives an answer preserving every
external life. At the queried family the private-setting accounting
in `Action.preserve` keeps the same strict inequality. Correctness
is impossible when a plan stops with two different live families.

[Exact.lean](Exact.lean) proves this induction using
`Inventory.exterior`, then proves `Exact.lower` for arbitrary query
and reply types. Its `Wall` premise requires a live subset with a
cycle at each prefix and an answer admitting a further such subset
for every possible next query. The proof allows the adversary to
discard wirings. Any deployment valid on the whole set must remain
valid on that subset.

## How to answer without knowing the future

Group the leaves into m = n/8 aligned octets. Think of the upper
tree as having m leaves. Keep A_i and B_i together in one octet,
represented by one token i. A free family is its own token.
This is a restriction on the worlds retained by the adversary.

1. A probe on A_i and B_i returns 8 and marks i. A repeat has the same
   answer. The other rules are independent of marks.
2. For two different tokens, use an upper-tree distance. In
   [layouts.py](layouts.py), a forest at a node records components
   of tokens with known relative sides. Each nontrivial component
   has two sides that can be reversed together. Inside each side
   a nested forest describes further splits. A singleton has no
   constraints. Empty sides are allowed.
3. Within a component, opposite sides force the current interval
   size. On the same side descend. Between components align the
   sides containing the queried tokens opposite to one another for
   the first candidate. The next candidate puts them on the same
   side and separates them one level lower. The merge keeps every
   old internal constraint. These choices give exact answers of
   16, 32 or, on the larger panel, 64.
4. Take the first candidate if it fits, with one exception at m=4.
   Avoid making a root component with four pair tokens and no free
   token on one side and just one singleton on the other. An extra
   measurement between the four could break the ordinary proof.
   In either fallback take the second candidate. The sweep verifies
   that it exists and fits whenever selected. This happened 12
   times at seven and eight times at eleven, after grouping moves.

The placement test reserves room for two pairs and four free tokens
per octet. It orients each split either way and recurses on the
resulting two children. A singleton can take any remaining slot of
its kind in the current subtree. Thus total capacity suffices for
singletons after the constrained tokens fit. Untouched pairs can be
filled at the root since r <= 2m. Unused addresses are finally
assigned bijectively to the remaining free families. All marked
diagonals are simultaneously long in an ordinary placement.

These reservations certify existence. The actual live set at a node
consists of the initially allowed wirings respecting the recorded
upper splits, pair membership in octets and marked diagonals. It
includes compatible placements beyond the reservation test. This
distinction matters for the three-pair case below.

## Why the sweep covers adaptive questions

[Census](census.py) starts with no constraints. It maintains a
representative for every reachable forest after k informative
upper-tree probes. The following are the reductions.

* Sort independent components and the two children at every split.
  The only leaf types needed at this point are pair and free. Any
  exchange of isomorphic components or reversal of an unoriented
  split simply permutes endpoint occurrences. Preserve multiplicity.
  The policy can know the identities. The reply rule ignores them,
  and the cycle check below considers every labeling and mark set.
* Enumerate all pairs of occurrences, each occurrence against a new
  token of either kind, and two new tokens of every available type.
  Merge identical successor lists only. All four choices of A or B
  across two different indices agree because the adversary keeps
  their queried octets distinct. Repeated or forced comparisons leave
  the same forest. A comparison within one pair is a diagonal check.
  The sweep fails if it ever has to answer within one octet for
  distinct tokens before the budget runs out.
* At depth k there can be at most d = b-k checked diagonals. Check
  every d-element set. Further marking only removes edges from the
  graph below. A cycle found with extra marks works with fewer.
  This covers repetitions, early stopping and every interleaving of
  the two types of question.
* Two occurrences i,j are neighbors in H when they fit together in
  one octet. Pin both to octet zero for this test. Any chosen octet
  can be moved to zero by flipping sides of the upper tree. The
  [second solver](individuals.py) restates the constraints as
  intervals on the XOR of individual octet numbers and constructs
  explicit placements for every retained edge of one representative
  per H and depth. The main computation tests every forest.

Orient H by the tournament and remove edges with both ends marked.
[Cycles](cycles.py) uses two tests. First, a subgraph with minimum
degree greater than (r-1)/2 has no sink, as the complete tournament
has indegree (r-1)/2 at each vertex. Otherwise try assigning the
residues in turn, pruning as soon as a directed cycle is formed.
Translation fixes the first label to zero. Scaling by a nonzero
square preserves every arrow and moves the second label to 1 or a
chosen nonsquare. The search verifies these two orbits. When a new
vertex is added a cycle occurs exactly when one of its successors
can already reach a predecessor, including a direct intersection.
All new paths go through the new vertex. At seven, independent sink
elimination checks every permutation for every distinct marked graph.

## From ordinary edges to actual letters

For each retained cycle edge i -> j use a placement witnessing their
edge in H. Each point below is an offset in that octet, written
(A,B). Other octets use ordinary slots. Every inter-octet answer
depends only on the upper tree.

* Ordinary slots (0,6) and (4,2) give two long diagonals and two
  negative cross cells of frequency 4. A named observer outside the
  two pairs sees both targets at equal frequency. A free family
  inside this octet may exchange its unused position between the
  two halves in two worlds. It can see either target at 8. This
  preserves every measured frequency involving the free family.
* If j is unchecked, slots (0,4) and (2,3) make both targets give
  8 at B_i. This also realizes a short diagonal at j. Only (i,j)
  becomes positive off the diagonal.
* If j is checked, i must be unchecked. Slots (6,1) and (0,4) give
  2 at B_i for target A_j. A second placement using the preceding
  edge of the cycle puts i in the short position of the previous
  construction. Now A_i also gives 2 at B_i. Both placements respect
  the whole calibration transcript.

Together these meet exactly the link requirements above. It is
important that the incoming edge can realize a short diagonal. In a
constrained forest an arbitrary other unchecked pair need not fit
next to i.

## Where three pairs matter

The only exception after the fifth probe has no marks. In traversal
order, indices 0,1,2 are in one half and 3,4 in the other. Indices
1 and 2 must occupy different octets, as must 3 and 4. Indices 5
and 6 are unrestricted. The ordinary graph has neighbor masks
`[6, 97, 97, 96, 96, 30, 30]`. There are 504 labelings with no
directed cycle on these edges.

In each such labeling exactly two triples of the form {0,x,y},
with x in {1,2} and y in {5,6}, form directed triangles. Put the
three pairs into a single octet in cyclic order using
(0,4), (2,3), (6,1). All reverse cells give 4. The three arrows
have frequencies 8, 8 and 2. Rotate the positions to give each
source a long overlap with its successor. The other member of
{1,2} occupies the other octet on this side. The other unrestricted index
can join it. Put 3 and 4 in separate octets in the opposite half.

The third observer can still matter. In particular B_x always
sees its incoming edge as negative. Put x with 0 and then with y
in separate ordinary layouts. These give a common 4 at B_x and
a common 8 at A_x. [Witnesses](witnesses.py) checks the entire
required support intersection for every observer from eight charts
per directed template, including both ordinary layouts. There are
eight templates, each valid for 126 exceptional labelings. Calibration
distances, off-diagonal cells, address permutations, private letters
and external counts are all checked after tape restoration.

## Independent counting check

[Bounds](bounds.py) reuses the same history and placement generator.
It verifies the graph argument by a different calculation. On
every t-element subset of the original tournament allow up to d
marks and ignore arrows between marked vertices. Compute L(t,d),
the smallest number of backward arrows over all subsets, marks
and orders. It suffices to use exactly d marks when t > d. The
recurrence tries each possible first vertex, charges all remaining
incoming arrows to it, and recurses without that vertex.

If any t vertices of H have fewer than L(t,d) missing undirected
edges, then every labeling retains a cycle. Otherwise a topological
order would account for every backward arrow of the marked
tournament by a missing edge, contrary to the count. This argument
can use a subset of H even when the whole-graph bound fails.

For example, after seven informative comparisons at eleven the
largest number of missing edges is 16, while L(11,2) is 19.
At nine comparisons the maximum is 30 and L(11,0) is only 20.
Of the 2,010 graphs at that depth, 1,979 pass on the full vertex
set. The other 31 pass on a subset of size six through ten. At
eight comparisons three graphs require a subset of size nine.
Counting settles every other depth at eleven directly. At seven,
four graphs still need a test after counting. Computing transitive
closure for all 5,040 labelings of each gives the same 504 cases
and checks their two available templates against the tape record.

## Upper bound, checks and limits

The [prior argument](../probing_cycles/AUDIT.md) gives the matching
upper bound. Check all but one diagonal. After deleting arrows between
checked vertices, every surviving arrow touches the same vertex.
A cycle would require a reciprocal pair, impossible here. The
conditions of `Inquiry.purchase` hold in the original binary tree.
The fixed partner questions work with binary answers and therefore
also with full frequencies. Conversely a controller asking a binary
predicate can be simulated by one asking the exact frequency and
applying that predicate locally.

[Experiment](experiment.py) reuses the frozen anonymous records,
decodes them from restored tape and regenerates these lists. It
replays both orientations and every partner-answer string through
[the existing deployment check](../../phase/calibration_stock/replay_stock.py).
The 65,486,848 assignments include each target with no fault or
one fault at each installed copy, including unused copies. The
[replay receipt](results.json) counts 4,428 tape loans. The generic
higher-fault extension uses the existing marker proof.

The [Lean certificate](proof.json) checks 88 declarations from six
files, allowing only propext, Classical.choice and Quot.sound. The
construction of the live world sets, tree arithmetic, enumeration
and matching of public records to the formal hypotheses are outside
the kernel. The bound assumes one pair per reliable calibration
question, deterministic guarantees and the fixed earlier purchase.
Combining several pairs in a single measurement, changing the
purchase or relaxing transcript equality would change the question.

carrier: catalytic_tape
geometry: exact pair distances, compatible wirings and unavoidable disclosure
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
