# How many branches must meet to certify just the final bit?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_branching
CORE_TARGET: general deterministic multitape and balanced S5
BRANCH_STATUS: OPEN
OFF_MOONSHOT: general proof procedure and all-width transfer, no new full-core solver
Research-Gate: diagnostic rank theorem with unrestricted rereads, no performance tuning
REPRO: python3 -B global_branching.py --check

## Frozen question

[Persistent goal](GLOBAL_CONSISTENCY_GOAL.md) · [Discarded products](GLOBAL_CROSSINGS.md).
Allow arbitrary input rereads. Ask for just the final answer, with no
questions on a designated history. A statement about the next row
can use any set of statements about the preceding row if the whole
transition implies it. Count one long deduction chain at the rank of
its hardest premise if every other premise is cheaper. Test whether
we can discover the least such branching rank without storing a row
or a proof. Charge preprocessing, side conditions, navigation, failed
search, control, exact return and all suspended work.

One mathematical test. Seek a uniform algorithm for general fixed
multitape dynamics. For balanced S5 permit all predicates on the head
and all predicates on overlapping one- and two-cell tape windows
separately, including non-point facts. Predict that the last written
bit still needs rank w for sufficiently large w, for every input.
Check exact-length mixing and pair coverage in both directions. If
pair coverage fails, report that failure and give the singleton
result. Test whether early writes defeat a claim about every bit.
Use the discarded-output control, a genuinely long dependency chain,
a joint predicate control and a broken return. Compare to direct
evaluation. Do not tune windows or restrict input order to save a bound.

Exhaust all inputs through width 5 for the sweep closure. On fresh
widths 32 and 33 check zero, one, alternating and last-single-one
inputs, full final oracle output and the induction behind the claimed
lower bound. Independently check a tiny instance by explicit premise
saturation and the general graph algorithm on small gate circuits,
including both borrowed starts. Stop after these checks.

## Result

**An answer alone can be discovered in O((r+1) log² T) total
workspace when it has a proof of branching rank r in the system
below.** No proof, true history, rank bound or favorable initial tape
is supplied. A chain of arbitrary length has rank zero. One more
level is charged only when at least two hardest premises meet. The
deterministic algorithm permits unrestricted rereads and accounts for
each suspended search. An explicitly discarded computation can be
ignored altogether.

**Exact transfer limit.** On the unchanged balanced S5 sweeps, give
the proof every implication valid across a whole sweep. Between
sweeps allow any predicate on the head, any predicate on a tape bit
and any predicate on two adjacent tape bits, with all overlaps and
an unlimited number of premises. For **every input at every width
w ≥ 27**, the minimum rank of the last written bit after t sweeps
is **exactly t** for t ≥ 1. In particular one answer needs rank
w=√T in this proof system. The proof uses no bound on reads, degree,
choice of premises or search time. It does use the specified boundary
between sweeps and separate head and tape assertions.

This closes the separated assertion method as a universal low-rank
guarantee. The [persistent objective](GLOBAL_CONSISTENCY_GOAL.md)
remains active. A proof rank measures a property of deductions.
It is not a space lower bound on every algorithm, nor even on every
way of evaluating these deductions. The result suggests a concrete
change to test next, namely jointly relating the head and tape during
verification. Simply granting a truth table for such a relation would
make the rank bound meaningless.

The graph surfaced [global readout](PHASE_CANCELLATION.md) and the
[weak prediction handoff](../../../../_refactor/handoffs/KBQA-20261224102109.md).
The direct [latest handoff](../../../../_refactor/handoffs/KBQA-20261224103023.md)
rejects costs manufactured by superfluous questions. The
[earlier global tableau](GLOBAL_TABLEAU.md) counted support per term
or field solve. Here any number of independently proved conditions
can constrain the very same step. The new cost is what happens when
their proof searches nest. The [suspension study](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md)
explains why charging only the innermost call would undercount.

## 1 · What can actually be proved?

Use a fixed deterministic machine with a time budget T ≥ 2 supplied
or computable within the stated bounds. Pad halts. Take configurations
as rows of O(T) letters over a fixed alphabet plus finite control. The
input is read-only with length ≤ T or restricted to the portion reachable
in T steps. Encode tapes as parallel tracks, each with a distinguished
head flag. A terminal state reports a Boolean answer. Equivalently,
test a specified final tape bit. Additional output bits can be requested
separately at repeated cost. Never use a write-only answer as storage.

Choose public stages and a finite set of projection types. In the
whole-sweep version a stage is a fixed finite-state transducer reading
a row in either direction. Its input and output controls are the
machine head state. Assertions at a boundary have one of these forms

    control belongs to A,
    letters in one interval of length ≤ b belong to B.

Use all subsets, including singletons, and all positions. The window
bound b and alphabets are constants. S5 uses b=2. Index each mask
explicitly. For S5 a head subset costs 120 bits, a pair subset four,
a singleton bit subset two, plus position, stage and type information.
The number of assertions per boundary is O(T) with possibly very
large constants. Multiple restrictions on overlapping windows are
allowed simultaneously. No joint predicate mixing the head and any
tape letters is granted.

At time zero any true assertion is an axiom, decided directly from
the initial conditions and input. At a later boundary **any** family
of assertions from the immediately preceding boundary can imply
a conclusion, provided that every legal predecessor row satisfying
the family has an image satisfying the conclusion. This includes
empty families. Test all such rows, even unreachable ones. There is
no truth oracle for the actual prefix. Every derived assertion holds
on the real computation by induction. Exact singleton facts for all
positions and control together determine the row, so induction also
gives completeness with sufficient resources. An assertion may be
used repeatedly. Measure its least rank across all finite proof
trees, including those obtained by unfolding shared subproofs.

An axiom or empty-premise step has rank zero. Otherwise let m be
the maximum premise rank. The new rank is m if exactly one premise
attains m, and m+1 if two or more do. This is the usual
[tree dimension in Horn verification](https://arxiv.org/abs/1512.03862).
One can equivalently check rank at most r by requiring all premises
of rank ≤ r and all except at most one of rank ≤ r−1. At r=0
the latter set must be empty. The rank never exceeds the stage
count using exact predecessor facts. Proofs can short-circuit:
a constant terminal map immediately certifies the answer at rank
zero even if the discarded prefix is arbitrarily expensive.

## 2 · Discover a proof without a saved proof tree

For a proposed bound r use a graph with one source and one vertex for
each assertion, including its time. The source reaches true initial
facts. For a conclusion C at stage i and a candidate predecessor H
at i−1 (or no H, represented by the source), include an edge H → C
exactly when

    H together with EVERY assertion provable at rank ≤ r−1
    at i−1 implies C across stage i.

At r=0 take no lower assertions. Test H for truth only through the
path reaching it. An edge from an impossible H is harmless. To see
soundness, follow a path, attaching lower-rank proofs as side children.
Only one child can need rank r. For completeness, follow the one
possible rank-r predecessor in a proof, using the source when there
is none. All other premises occur in the lower family. Adding true
assertions cannot destroy implication. This proves the equivalence
in both directions, including situations where no single lower proof
contains the intersection of all the useful side conditions.

No graph or list of these side conditions is stored. To disprove an
edge, look for a word satisfying H and avoiding every excluded local
value, whose transition violates C. Generate the allowed masks one
at a time by testing lower provability, with fresh recursive calls
only at rank r−1. In sweep order track the last b−1 letters and the
transducer state. Check intervals when their last letter is known.
Keep enough output letters or a flag for violation at the specified
output interval. For head conclusions check the terminal control.
Index windows in physical coordinates, reversing their order in a
reverse scan. Enumerate the finite incoming control choices. Carry
a bitset of possible finite automaton states to the next position.
This recognizes existence of a violating word with O(log T) bits
besides suspended lower calls. An empty set of witnesses certifies
the edge. All lower questions can be regenerated as often as needed.

**General multitape coverage.** A single ordinary step also has a
finite-state check on a pair of rows. Guess the fixed tuple of
scanned symbols and the old finite control by enumeration. Check
exactly one flag per track, check the symbols there, check writes
and that every new flag has the prescribed neighboring old flag.
End markers and a one-position delay suffice. The transition table
validates the next control. Reject malformed rows. The read-only
track must copy unchanged. Initial values are enforced at time
zero. If the convention fixes read-only data on all legal rows,
check that data at all scans and charge each such access. For the
S5 lower bound the row is mutable and **every** head and tape pair
is legal. Intersect the finite-state step check with the window
tests above. The construction is uniform for any fixed machine.
A prescribed logarithmic-space generator can also choose stages,
provided their number is polynomial and each check has the stated
cost. Guessing a whole new stage decomposition is outside this bound.

Use [directed reachability by bisection](https://cs.uwaterloo.ca/~eblais/cs365/w26/space)
on the graph. Recurse on paths of at most half the length, allowing
idle steps, and enumerate the middle assertion. The graph is layered
with at most polynomial path length. At each of O(log T) levels
retain O(log T) bits for endpoints, middle index, counter and result.
An edge at the bottom may launch many lower searches in sequence.
Each keeps the complete pending bisection and edge test above it.
Thus with fixed constants for alphabets, window size and machine,

    space(r) ≤ space(r−1) + O(log² T),
    time(r)  ≤ 2^O(log² T) (1 + time(r−1)).

Each generated entry, full mask enumeration, finite-state scan,
input repositioning up to O(T), and one-at-a-time launch of lower
questions is included in the second recurrence. Vertex identifiers
take O(log T) bits even though their constants can be large. Try
both answer literals with r=0,1,..., discarding failed searches.
Return at first success. No inconsistent literal can ever pass.
The total cost is O((r+1) log² T) space and 2^O((r+1) log² T)
time at the first successful rank. For example, a uniform proof
bound r=O(T^(1/2−δ)) with fixed δ>0 would suffice, absorbing
logarithms by a smaller fixed exponent saving. There is no such
general bound here.

For a gate DAG, use a vertex per signed wire and permit a step
from its own input wires only. Check implication by enumerating
the gate table. This is the small executable graph example. The
same rank argument applies without requiring all wires to be
live simultaneously. It is separate from the stronger whole-sweep
implication check used below.

All arithmetic is exact. The clean version never touches the
borrowed tape. To route an input bit through a borrowed accumulator,
save its starting value, XOR the input into it, take the difference
and XOR that difference back **before** returning or branching.
Charge the borrowed bit, saved bit and temporary answer, irrespective
of how many calls use the cell. Each use is independent of the seed
and is complete even on failed searches. The clean version avoids
this cost. No catalytic advantage is claimed.

## 3 · Why the last S5 bit needs the full rank

Use the unchanged [core law](../moonshot_core/core_wall2_harness.py).
The head is a permutation p of five objects. Reading bit a sends
p to p g_a, then writes a XOR f(p g_a). The two sweep directions
use different generators and output functions. Number offsets in
the order visited on that sweep, starting at zero. Two finite facts
about these public tables suffice.

1. Starting at the identity, the numbers of head states reachable
   by words of **exactly** successive lengths starting at zero are

       left to right   1 2 4 7 12 20 32 48 68 87 106 114 119 120
       right to left   1 2 4 8 15 27 47 72 100 117 120

   Compute the next set by taking both right products of every
   current state. Left multiplication transfers the result to every
   incoming head. Any fixed continuation permutes the head set.
   Therefore L=13 freely chosen letters suffice in either direction.
2. For each direction and **each fixed input pair**, varying the
   incoming head over all 120 elements realizes all four output
   pairs. The [receipt](global_branching.json) gives the eight
   histograms. Both the indexed core and an independent permutation
   implementation check every case. Singleton coverage follows too.
   Any fixed preceding word merely permutes the 120 possible heads.

**Invariant.** For w≥2L+1 and t≥1, every assertion of rank strictly
below t after sweep t is either tautological or a tape assertion
whose interval **starts before offset L** in that sweep. It may
extend through offset L. In particular, all those nontrivial
assertions together constrain at most the first L+1 visited bits.
There is no restriction on the actual input.

Proof by induction. In a derivation of rank ≤ t−1 take the last
inference. At most one premise H may have rank above t−2. At t=1
there are no cheaper premises. At t>1, by the invariant for t−1,
all cheaper premises together can constrain only the first L+1
positions of the previous sweep. Because direction reverses these
are the **last** L+1 positions now. They impose no constraint on
the incoming head. The first L positions now are disjoint from
them. Use the actual predecessor row only to prove existence of
consistent choices in the following cases. The search never gets it.

* If H is absent or about the head, fix a permitted incoming head.
  Fix all but the first L input bits to their actual values. Leave
  those L free. The first finite fact gives every head immediately
  after this prefix, hence every final head. It also gives every
  head just before each interval starting at offset ≥ L, since
  the intervening bits are fixed. The second finite fact supplies
  every output pattern there, even for a pair at the far end.
* If H is about the tape, fix the **entire** actual predecessor
  tape. The incoming head is unrestricted. The same two conclusions
  follow from permutations and pair coverage, now at every offset.

Thus no proper head predicate or proper interior window predicate
can be implied at that rank. The argument uses the premise truth
on one real run and exactly the other legal predecessor rows permitted
by the proof rule. It applies to arbitrary overlapping restrictions,
including non-singleton masks. This proves the invariant.

The last bit is at offset w−1. A correct singleton answer therefore
needs rank ≥ t. Exact facts for every predecessor projection give
rank ≤ t. This proves equality, even when the proof may be selected
after seeing the input. The argument also proves exact rank t for
every proper true head predicate or true proper window predicate
starting at offset ≥ L. It generalizes to other alternating sweeps
with permutation head updates, exact-length head coverage L and
full output coverage for each fixed input window of length ≤ b.
The sufficient width then is 2L+b−1. No assumption that such
coverage persists at larger b is made.

### What would invalidate the inference?

* Early cells need not have that rank. At width 2, input 01, the
  head after the first sweep already fixes the first write of the
  reverse sweep regardless of that sweep's input. The bit has rank
  one after two sweeps. Even for the **last** write, three width-two
  inputs require rank two and one requires rank one. Width 27 is
  a sufficient threshold. We did not optimize it.
* Joint statements change the problem. Allow every predicate on
  a whole configuration. Start with the final answer predicate
  and pull it back through each transition by preimage. This is
  a single chain of rank zero, even for S5. A literal truth table
  takes 120·2^w bits per S5 predicate. Storing one, testing its
  initial truth or generating it by recursive simulation is a real
  cost. The small-rank theorem requires efficiently indexed claims
  and implication tests. An arbitrary joint table violates both the
  intended budget and the fixed window assumption.
* The proof concerns a forward proof tree. It need not apply to
  backward constraints between multiple times, joint head and tape
  statements, unrestricted program transformations or a direct
  simulator sharing an already computed row. The time parameter w²
  counts the original cell visits. A sweep is one inference stage,
  never a free physical instruction.

## 4 · Tests, comparison and stop

    python3 -B -W error global_branching.py --check
    python3 -B -W error global_branching_audit.py

[Executable reference](global_branching.py) · [Independent audit](global_branching_audit.py)
· [Receipt](global_branching.json). The frozen prefix through “Stop
after these checks.” has SHA-256
e3dd8ead840a6dc5b198383564a6ca73b4ab1580b2d39a3ad8c211c88ecbfb8a.

The dense S5 check stores minimal sets of possible values per
projection at each rank. A superset is always weaker. For each
candidate exceptional premise intersect it with the lower context,
apply the sweep to all surviving rows and project the result. Keep
incomparable masks separately. Intersecting them all as a single
exceptional premise would give unearned deductions. The direct
small check intentionally stores O(120·2^w) states and families.
It measures rank and validates the semantic rule, not simulator space.

| Width | Exhausted inputs | Last bit at rank w−1 | At rank w |
|---:|---:|---:|---:|
| 1 | 2 | 0 | 2 |
| 2 | 4 | 1 | 3 |
| 3 | 8 | 7 | 1 |
| 4 | 16 | 9 | 7 |
| 5 | 32 | 13 | 19 |

Full S5 head and tape matched the immutable oracle in all 62 small
cases and eight further cases at widths 32 and 33. The latter checked
the free-prefix invariant by propagating the possible heads with the
actual remaining suffix fixed. No large rank table was built. The
independent audit recomputed exact-length coverage from all words,
the pair laws from tuples, all eight larger outputs, and width-two
last-bit ranks by explicitly forming conjunctions of premise truth
sets over 480 states. It also pulled a joint predicate back over
these states to check the rank-zero control.

The graph implementation searched all pairs of two-input Boolean
tables on the prescribed two-gate DAG and all four inputs under both
borrowed starts. Rank zero sufficed in 1,408 checks and rank one
in 640. Three XOR gates on four inputs required rank two in all 32
seeded checks. A 128-step negation chain took rank zero, and replacing
its terminal question by an explicit constant required zero input
reads. The program follows public unary projections directly and
checks for a terminal constant before bisection. These are optional
exact shortcuts. More subtle constants might require real proof
search. The 541,658 instrumented reads returned their starting bits.
Skipping the return after reading one broke both starts. Independent
gate truth-table minimization matched the rank counts. A direct
Boolean evaluation is cheaper on these little examples.

For the [S5 rolling baseline](TEMPORAL_REUSE.md), w² transitions
and w+6 bit_length(w)+31 charged bits suffice. At rank w the
discovery bound O((w+1) log² T) offers no improvement. The general
[Williams simulation](https://arxiv.org/abs/2502.17779) already
gives O(√(T log T)) space without an extra proof assumption. No
solver has been submitted for the three immutable core tasks.

**Decision.** Retain the uniform discovery theorem. Prune the
separate-head and adjacent-window proof as a universal guarantee.
An informative next mechanism must give a small explicit interface
for head and tape **together**, a charged implication check and a
way to find the necessary assertions without a projected history
oracle. Rank zero obtained by hiding the entire answer in an axiom
does not count. No tuning of widths, seeds or premise ordering.

carrier: catalytic_tape
geometry: proof trees with one continuing premise and lower-rank side conditions
tape-native loop: read, accumulate, extract difference, restore before returning
repro: python3 -B global_branching.py --check
hardware dependency: none
