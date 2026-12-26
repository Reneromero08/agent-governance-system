# Audit of the calibration decision

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

[Report](README.md) - [Protocol](PROTOCOL.md) - [Replay](results.json)
- [Kernel check](proof.json)

## Setup and costs

Use the binary trees of the [preceding study](../../geometry/collective_obstruction/AUDIT.md).
There are r >= 3 designated low families A_i, their r distinct partners
B_i and other families. The total n is the first power of two at least
4r. Every family has two settings. Every observer knows its own private
letters. An external observation has frequency equal to the size of
the smallest binary interval containing the two leaf addresses. In
the code the normalized letters for frequencies 2 and 8 are 2 and 4.

For every ordered pair i,j, cell (i,j) means the external frequency
of A_j at B_i. The initial calibration establishes that each diagonal
is 2 or 8. Each off-diagonal cell is either known to be neither, or
untested. Write i -> j in G for an untested cell. No self-arrows or
reciprocal pairs are allowed here. Known positives form a perfect
matching between the low group and its designated partners. Thus the
public record determines the entire graph up to the choice of names.
The observer is told the low group by the previous purchase. A blind
inference of that group from uncalibrated raw data is outside this test.

Each low family gets 2f+1 single-use copies and every other family
gets 2f+2. The target stays fixed, with up to f arbitrary answer
inversions. Equality means the deployment has the same questions,
answers, stopping time and correct decision under any two surviving
wirings with the same target and faults. Calibration is reliable and
its transcript is public. Only extra calibration questions cost here.

## A fixed list for every answer

Pick a set D of diagonal checks. A check distinguishes frequency 2
(short) from 8 (long). Delete arrows with both ends in D. Choose a
set C of further arrows hitting every remaining directed cycle.

1. At a checked row the deployment predicate will select the actual
   diagonal frequency. An unchecked row uses "2 or 8".
2. For each cell (i,j) in C, measure whether it is 8 if i is in D.
   Otherwise measure whether it is 2 or 8. The list, including every
   predicate, is determined **before** any answers are seen.
3. A short checked row can isolate itself. There is just one sibling
   in a perfect tree. At two long checked pairs, neither cross cell
   can be 8. Indeed, if A_i, B_i are in opposite halves of an octet
   and B_i also sees A_j across those halves, A_i and A_j are on the
   same side. B_j must then be with B_i. Both off-diagonal cells
   would be 8, contradicting at least one initial negative.
4. After screening high families and resolving any short checked
   targets, the only possibly varying replies lie on a subgraph of
   G minus C and the arrows internal to D. It has no directed cycle.
   The program also allows choosing any useful certain split first.
   In the formal proof the short vertices remain as sinks. Their
   incoming arrows can still be uncertain.

Why can a fully known row always split? A surviving subset of two or
more vertices has a sink i in the remaining uncertainty graph. If
some other survivor j lacked an original arrow from i, row i gives
a definite yes on itself and a definite no on j. Otherwise i originally
pointed to everyone else. No one else could point to i. Take a sink
of the subset excluding i. It is still a sink in the whole subset,
and it has a definite no on i. This is `Inquiry.usable`.

A chosen row has one fixed predicate. On each child that predicate
is constant over all remaining candidates. It can never be the
witness to a needed split later on that branch, so one copy per
partner after screening suffices. The earlier marker construction
then covers any f. The [program](repair_deploy.py) considers all
useful rows and prefers the most balanced split.

## Why adaptive questions cannot lower the worst case

Follow a branch where every additional question reports as if every
diagonal were 8 and every other cell were in the pooled "other"
category. This includes arbitrary binary predicates of these three
categories. Count as checked even a probe whose answer reveals less.
Let D be the set of diagonal indices touched and C the off-diagonal
arrows touched. Repetitions and tests of already settled cells can
only increase the cost.

The following address witnesses are compatible with that branch.
Group the leaves into aligned octets. Write a pair as (A,B). Use
ordinary slots (0,6) and (4,2) within each octet. These give long
diagonals and off-diagonal frequencies 4 within an octet and at
least 16 between octets. All addressings below fill unused names
bijectively. There is room for at least r pairs.

* For any two different indices put them in ordinary slots across
  the root. An unnamed observer can likewise be put across the root
  from any specified low family. These are the common external
  overlaps at nonpartners, one witness at a time.
* Suppose the residual graph has a cycle. It must contain at least
  two unchecked vertices. A cycle with no unchecked vertex has no
  edges, and with one unchecked vertex it would need a reciprocal pair.
* For any surviving arrow i -> j with j unchecked, put i at (0,4)
  and j at (2,3). At B_i both low targets can give frequency 8.
  Only cell (i,j) changes to a positive off-diagonal answer.
* For i -> j with j checked, i must be unchecked. Put i at (6,1)
  and j at (0,4). Cell (i,j) has frequency 2. In a second world put
  i and another unchecked vertex at (0,1) and (2,3), making i's
  diagonal 2 as well. All other cells stay negative off the diagonal
  in the latter world.

Each special octet uses two slots, leaving room for r-2 ordinary
pairs. These overlaps meet `Cycles.Witness` for the residual graph.
The earlier necessity theorem forbids keeping every A family low
if a cycle remains. This applies to all binary deployment tests,
including ones that distinguish different negative frequencies.

Thus every successful adaptive policy has a possible path long
enough to pay for a set D and a cycle-breaking set C. The fixed
list above suffices. With no diagonal checks the same lower proof
uses D empty, and the original comparison alone suffices for C.

At most r-1 diagonal checks always suffice. A residual graph with
just one unchecked vertex has no cycle. Conversely, a set D plus
one endpoint per paid arrow meets every original cycle, so its size
cannot beat the prior cost in extra copies needed at fixed calibration.

## Optimization

[The planner](question_plan.py) computes the least number of arrows
to remove for acyclicity. Every acyclic graph has an ordering with all
arrows pointing forward. Place a vertex last, pay for each of its
outgoing arrows to earlier vertices, and optimize the smaller order.
Take the minimum over last vertices. An arrow internal to the set of
checked long vertices is free. This gives F. A second recurrence
either pays F now or spends one check and adds a vertex to D on the
hard branch. The verification enumerates all D to check the optimum.

The small independent control enumerates all vertex orders and counts
backward arrows. There are 27 and 729 labeled oriented graphs on
three and four vertices, respectively. Of these, 568 need no checks
and 188 need one. For five vertices we additionally scanned all 59,049
orientations allowing missing edges. The distribution of F was 29,281,
26,014, 3,730 and 24 at prices 0, 1, 2 and 3. If F <= 3, adding the
diagonal option cannot improve it. Checking one diagonal erases no
arrow, two erase at most one, and three already cost three.

### One unrestricted question

On the five-vertex panel a single further frequency query at any two
of the 32 families has a hard branch even if it returns the exact
frequency. On a partner pair take 8, covered by the single diagonal
case above. Otherwise require the queried pair to straddle the root.
This can disable the two-index imitation witness on at most one
oriented arrow between those two indices.

[The check](hard_answers.py) enumerates all 496 pairs, including 451
with at least one unnamed family. For each of the 491 nonpartner
cases it verifies simultaneous root overlap at each needed receiver
and a single-arrow octet placement for every other possible arrow.
The verified patterns are reused across graphs. Addresses of unused
names are assigned by symmetry. Each half has at least six spare
addresses and a witness needs at most three distinct free names.
The first version of this check put four indices in one half and
one in the other. It missed disjoint simultaneous root constraints.
Alternating the ordinary slots across the root realizes the necessary
two-versus-three partitions. This change enlarges the witness set
without changing the problem.

Any F >= 2 still leaves a cycle after losing at most one arrow.
This proves the unrestricted price is exactly two for the 3,730 cases
with F = 2. When F is zero or one, zero-question feasibility already
determines the optimum by the prior cycle result.

### Two unrestricted questions, exploratory

The 24 graphs with F = 3 are precisely the relabelings of i -> j
when j-i modulo 5 is 1 or 2. [The additional script](two_probes.py)
enumerates that orbit, checks F by all vertex orders and matches the
size to the independent census. A stronger challenger may adaptively
request **the exact frequency** of any pair, twice. Answer 8 for
a partner comparison and 32 for every other pair.

Use 410 concrete address permutations of the representative graph,
with fresh anonymous letters. Keep the root side of every index and
its partner category. With two probes, the hard replies depend only
on those data and the root sides of any free names involved. Enumerate
all such assignments for the involved free names. Within a half, any
one of them can use any free slot, with at least five spare positions
for the others and an unqueried representative together. This accounts
for permutations of the free names without listing every permutation.

All 496^2 ordered pair choices, with repetition, reduce to 1,011
patterns of constrained names. For each, the compatible subset already
exhibits a linked triple of low families. Giving the adversary fewer
than all compatible worlds strengthens the check. The actual pool
can only add overlaps. The same hard reply rule works before knowing
the second question. Thus no adaptive policy with two exact readings
can meet the transcript condition. Binary predicates cannot improve
on the full frequencies. Three original binary comparisons suffice.
The [supplemental receipt](unrestricted.json) records the digests.
This closes the price at r = 5 for the wider menu. It does not extend
the 7 or 11 vertex claims beyond the registered calibration menus.

## Conditional means

The prior is uniform on full compatible assignments of named families
to leaves before asking any extra questions. Every wiring has the same
tree symmetry multiplicity. The reported averages do not assume that
the short or long answers are independent or equally likely.

### Counting the compatible population

Every designated pair is contained in an octet. The [counting
code](octet_prior.py) enumerates all injections of one through four
oriented pairs into eight positions. It rejects wrong diagonals and
reciprocal positives. No four-pair layout survives. For each set of
labels fitting in one octet, it retains a local layout if its positive
off-diagonal cells are a subset of the omitted arrows. All comparisons
between octets are automatically negative.

In the remaining set pick the least index. Choose at most two companions
for its octet and multiply by the number of available labeled octets,
the local multiplicity and the count for the remaining indices. This
partitions assignments uniquely. Unnamed families contribute the same
factor (n-2r)! to every count. For a wiring count divide by 2^(n-1),
one child exchange per internal node of the tree. For the means both
constant factors cancel.

The ring status distributions at r = 3 and 4 also agree with a direct
leaf recursion fixing the first low address at zero by XOR translation.
The three-ring population is 9,015,300 wirings, matching the original
case. All 128 and 2,048 diagonal answer patterns in the dense cases
have positive mass.

### When can a diagonal-only policy stop?

For the two dense examples the lower certificate also works after
any fixed pattern of diagonal answers. Remove the diagnosed short
vertices. Among the remaining vertices delete the arrows internal to
the diagnosed long set. If this graph still has a cycle, at least two
of its vertices are untested.

To see why the lower bound persists, let k diagonals be confirmed
short. Place all remaining r-k diagonals long. Pair like types within
octets and use a singleton at each odd remainder. This takes

    ceil(k/2) + ceil((r-k)/2)

octets. At r = 7 and 11 that is respectively four and six, within
the available four and eight. For a surviving cycle there are at least
three designated long positions. Two chosen ones can therefore be
placed in separate octets across the root. A diagnosed short and a
long can also be placed across the root. The single-arrow layouts
consume two long positions in place of one long octet. For a witness
needing a short diagonal at an unchecked vertex, change two unchecked
positions from long to short. The number of octets required stays
unchanged. Thus all overlaps needed for the cycle obstruction remain.
When there is no cycle the controller can stop by the upper argument.

The count of optimal fixed purchase sets by number of diagonals
shows that each minimizer is exactly r-1 partner checks in both dense
cases. On the all-long branch no repeated or uninformative question
can occur at that budget. As a result the fixed-order comparator
covers every fixed list at the optimal worst-case price, with a
decision to stop allowed after every reply.

### Scheduling the queries

[The scheduling code](response_order.py) uses integer weights.

* For a fixed order, add the mass still unresolved at the current
  prefix to the minimum future sum over choices of the next checked
  vertex. For each checked set the unresolved mass sums the exact
  weights of the answer patterns above. Monotonicity of resolving
  ambiguity makes this valid even when some histories stop early.
* For an adaptive order, condition also on which checked vertices
  were short. If unresolved, pay the current mass and minimize the
  sum of the two child costs over choices of the next vertex.
* The last variant can instead buy a terminal batch of F comparisons
  on the remaining graph whenever the total path stays within budget.
  Checked long rows use the predicate selecting frequency 8. If their
  original question would have been a yes at 2, that distinction matters.
  All comparisons in a terminal batch are paid. The policy never
  branches back into partner diagnosis after starting this batch.

A separate forward replay follows every full diagonal pattern through
each selected policy and recomputes the weighted depth histogram.
The fixed-order, adaptive partner and terminal-batch means agree under
a fresh renaming and exchange of the two sides. Optimization covers
these specified policy classes. The batch is the stated construction,
with no claim of unrestricted average optimality.

## Evidence and limitations

* [Experiment](experiment.py) constructs a public transcript from
  recoded letters on a legal tree with shuffled name IDs, report order
  and pair direction. Only the stock and public comparisons enter
  the planner. Held-out IDs check the recovered relation. The prior
  used by the scheduler is computed from that public relation.
* Direct comparison plans of length over one are checked on every
  feasible projected bit string using the octet enumeration. The
  particular 20-question lists selected after shuffling had 1,324
  possible reply strings each. A preliminary unshuffled list with
  the same cost had 1,236. The ten-partner lists cover all 1,024
  strings each. Adaptive deployments check both partner outcomes and
  every bit string of every final batch, including possible excess
  strings in the outer bound.
* The prior independent [replay](../../phase/calibration_stock/replay_stock.py)
  checks every reachable target path on the enlarged letter supports,
  copy counts, uniqueness and each possible single faulty copy,
  including unused copies. Program counts include repeated controls.
  The main run restored the tape on 26,802 loans and checked 11,448
  programs. The extra two-probe study used 410 further loans.
* [Inquiry.lean](Inquiry.lean) defines the three-category observations,
  adaptive policies, fixed lists and calibration transcripts.
  `adversary` proves the path obstruction. `purchase` constructs
  an answer-independent purchase and answer-dependent deployment.
  `minimax` proves their budget equivalence for every f given
  `Tree`, `Realizes`, local readability and the finite roster. The
  eight-leaf constructions, enumerations, recognition of the public
  graph, probability calculations and links from the Python data to
  the Lean premises are outside the kernel. [FormalGen](proof.py)
  audits every declaration and permits only propext,
  Classical.choice and Quot.sound.
* This is a synthetic readout experiment. It holds stock fixed after
  initial calibration. It does not optimize the initial calibration
  branch, allow calibration faults or infer a law of physical sensors.

carrier: catalytic_tape
geometry: directed cycles, diagnostic questions and the remaining deployment ambiguity
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
