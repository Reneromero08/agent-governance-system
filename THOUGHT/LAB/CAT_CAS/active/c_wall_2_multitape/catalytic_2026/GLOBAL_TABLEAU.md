# Global checks that overlap across time

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_tableau
CORE_TARGET: general C-Wall 2 and balanced S5 local law
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof mechanism and falsifier, no new core solver
Research-Gate: diagnostic strong transfer test with fixed mathematical controls
REPRO: python3 -B global_tableau.py --check

## Fixed question

[Active goal](GLOBAL_CONSISTENCY_GOAL.md) · [Previous test](GLOBAL_ACCESS.md).
Allow arbitrary rereads. Replace observations of a time cut by products of
facts at *any* times. Ask whether one can generate a global certificate
for a final bit using small support, without a private proof transcript.
Charge the discovery procedure, all input probes and work, precision,
dirty return, control, recursion and addresses. First use equalities
between two products of local facts. Then allow XORs of products and
require a deterministic workspace bound for discovery in both cases.
A generator may reread the same gate arbitrarily many times.

One transfer test, no optimization. Compare AND and XOR on the same
triangular dependence diagram of height h, with a fast source and a
direct answer from the base. Try to prove that the first proof system
requires support Ω(h) even with arbitrary backward and forward use of
every valid local pair of products. Test whether the linear system can
escape that barrier. Require a constructive shortcut for AND using
overlap, including the all-ones case. A necessary linear support prunes
universal use of the product-pair method. No lower bound on arbitrary
representations follows. Stop after the proof and these checks.

Fixed checks. Audit all local product equalities, all base assignments
through height 4, a fresh height 5 for the support argument and a larger
AND trace at 32 base bits. Test loss of a gate equation, unsupported
reverse inference and dirty erasure. Check the unchanged balanced S5
cell in both directions, then whole instances through width 6. Compare
with direct computation. Do not promote local inference to a complete
S5 solver. Require an explicit counterexample to any claimed shortcut.

## Decision

**The same computation can need h+1 simultaneously named facts in one
proof language and just one per term in another.** The example is a
triangle of XOR gates of height h. Even the best possible order of
forward and backward local replacements needs h+1. Linear combinations
of local equations determine the answer with single-wire terms. This
distinction holds for every assignment and every height.

There is a constructive result for a general computation below. If its
answer follows from checks supported on k wires at a time, generated
across the *whole history*, we can discover it deterministically in
O((k log T)²) bits. A version with R rounds of promoting consequences
uses O(R (k log T)²). No proof is supplied to this algorithm. **The
missing step is a small enough bound on k and R for arbitrary machines.**
Prune the universal small-support product-pair hypothesis. Keep the
[main question](GLOBAL_CONSISTENCY_GOAL.md) open.

### Why this test

The graph led to [local gluing](PHASE_CANCELLATION.md) and the
[adaptive access card](../../../../_refactor/handoffs/KBQA-20261224091916.md).
The earlier [cut calculation](GLOBAL_CONSISTENCY.md) allows errors
between adjacent blocks subject to a family of checks on one state.
Here a single term can involve gates arbitrarily far apart, from
different sweeps, and the same variable can appear in arbitrarily many
terms. No read schedule or probability assumption. No numerical
consequence of abc or RH is used. The [prior pair bound](../../riemann_holtz_2612/observer_minimum/PEBBLE_RESULT.md)
counts values in a particular S5 replay model. Here a move is any
two-product equation valid on a local truth table, in context.

There is related work connecting [Nullstellensatz and reversible
pebbling](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CCC.2019.18)
for pebbling contradictions. We use deterministic gates with their
entire truth tables, including backward implications. The arguments
below derive their own rules and bounds. No priority claim.

## 1 · Two ways to discover a certificate

Fix a constant-alphabet deterministic multitape machine with time
bound T ≥ 2. It suffices to use an ordinary public circuit of poly(T)
constant-arity gates. Pad halted computations. Store a symbol and head
flag per reachable cell and tape in each time slice. Select each scanned
symbol by gating with head flags and reducing by a binary tree. Apply
the fixed transition table, broadcast the write and moves, and update
each cell using its flag and neighboring flags. Keep the answer latch.
Initial data are separate unit constraints supplied by reading the
input. This gives O(T²) gates. A constant number of binary indices
suffices to generate a gate or wire address and its relation in
O(log T) space. The circuit itself is never stored. More compact
uniform descriptions work too. We charge an available bound T or its
uniform computation. As usual take inputs of length at most T or
only the portion accessible in T steps from the start. An addressed
input protocol must also charge addresses and physical scans.

A fact [v=a] specifies a value on one wire. A product is conjunction
of at most k facts at arbitrary locations. Drop duplicates, send
contradictions to zero and include the empty product 1. Every wire has
a finite fixed alphabet. Initial inputs may be reread whenever needed.
Truth below means truth on the actual circuit run.

**A. Two products.** Take every equality between two products valid
on one gate table, or on a fixed input. Multiply both sides by any
common product of facts and normalize, keeping sides of support ≤ k.
Only relevant local factors and up to k context facts need be listed
for nonzero sides. For zero sides one can just list the local
contradiction or impossible local pattern. Join the resulting products
by an undirected edge. The true output literal is certified when it
connects to 1. No false literal can do so. Linear combinations over
GF(2) of these very same two-term rows add no more pair identities.
Indeed a path telescopes, and a component parity separates disconnected
vertices (handle the zero vertex by fixing its value).

There are at most (poly(T))^O(k) named products. Pad to fixed-length
codes, isolating invalid names. Adjacency is decidable by enumerating
a gate, local patterns and context, using O(k log T) bits and
T^O(k) time including generation and input travel. Apply
[Reingold's undirected connectivity algorithm](https://eccc.weizmann.ac.il/eccc-reports/2004/TR04-094/index.html)
to the virtual adjacency matrix. A read request saves its address,
generates one symbol and releases the workspace. Total space
O(k log T), time T^O(k), with no transcript or edge list. This is a
sufficient condition whenever k log T = O(T^(1/2−ε)).
A large support lower bound rejects this specific small-k hypothesis.
A regular large product might still admit a shorter description.

**B. Sums of products.** Allow every parity identity on one gate,
including all linear dependencies of its finite pattern columns over
GF(2). Include wire identities, e.g. the sum of the labels is 1.
Multiply by contexts, cancel and keep rows with at most k distinct
wires **per term**. Contexts of size at most k suffice since any
surviving term contains the context. Columns are products. Rows are
generated individually just as above. Validity on the finite table is
checked by enumeration. The per-gate constant can be large.

Test membership of 1 + [output=b] in the row span by checking whether
appending the query changes rank. A membership proof for b is sound
because the vector of all actual products kills each row. If neither
bit passes, report unknown. A linear functional killing the rows
but disagreeing with the query is a certificate of nonmembership.
It need not describe a physical history. In either method a known
uniform budget is required, or a bounded schedule trying increasing
budgets and returning unknown on exhaustion.

### Deterministic rank with no free elimination table

Let A have m rows and n columns over GF(2), with indices starting at 1.
Use formal variables t,z and diagonal matrices X,Y with entries z^i
on rows and z^j on columns. Define

    B = X A Y Aᵀ
    D = det(I + t B).

The highest t-degree of D equals rank(A). Expand in principal minors,
then by Cauchy–Binet. The coefficient at t^s sums z^(sum I + sum J)
over nonsingular s by s minors A[I,J]. There are none above the rank.
At rank r the row and column bases can be selected independently.
Every pair gives an invertible minor, since the selected rows span
the row space and the selected columns are independent. In each list
the greedy earliest basis is componentwise earliest in sorted order
by comparing prefix ranks. It uniquely minimizes the sum of indices.
Thus exactly one minimum exponent survives at r, even in characteristic
two. The identity term handles rank zero. Unweighted A Aᵀ can vanish
even for nonzero rank, as two copies of the row [1,1] show.

Here is a scalar-entry implementation. Work modulo t^(m+1), retaining
z-degrees through m(m+n). In the successive trailing principal blocks
of I+tB the constant term is identity. Eliminate the suffix after i
by the Schur complement. The ratio of consecutive determinants is

    F_i = 1 + t B_ii + sum from q=2 to m of
          t^q B[i,S] (B[S,S])^(q−2) B[S,i],    S = {i+1,...,m}.

The inverse is the finite geometric series at this precision.
The determinant is the product of the F_i. Request one coefficient
at a time. Bisect the product and loop over the splits of both
degrees. Within a factor, bisect the length of a matrix walk,
loop over its middle vertex in S and split the z degree. For length
one a B coefficient at z^e is A[i,e−i] A[j,e−i] on edge i→j if the
column exists, otherwise zero. All accumulators are single bits.
Recompute children from indices. No root finding, advice, numerical
conditioning or stored polynomial. Scan degrees from the largest
down to find the rank.

For N = max(2,m,n) there are O(log N) frames of O(log N) bits each,
polynomial branching per frame and two sequential entry queries at a
leaf. Hence O(log² N) bits and 2^O(log² N) time plus the charged cost
of generating entries at every leaf. With N = T^O(k) the stated bound
follows. The [scalar replay](global_tableau_audit.py) checks the
reduction on all 640 binary matrices of shapes 2×3, 3×2 and 3×3.
It deliberately reruns subproblems. Python objects measure neither
bit space nor speed.

### Dynamic version and the actual open threshold

After a solve, allow any proved wire value to become a unit equation
in the next solve, including its context multiples. Use only proved
values, including those proved previously. To generate a row relying
on such a value, ask the prior level for membership and substitute an
all-zero row if it fails. Use a fixed padded index set. Recursion
strictly decreases the level. No array of proved values or decisions
is available to the caller. At R ≤ poly(T) levels, including the first solve,
the total bound is O(R (k log T)²) space and 2^O(R (k log T)²) time,
including repeated physical input scans, address generation and all
suspended callers. The method needs no dirty bits. Any borrowed bank
left untouched is restored for every seed. A two-touch parity read
can use one counted dirty bit as below, but has no space advantage.

For fan-in b, k ≥ b+1 suffices to infer an output when all its input
values are available as units. Multiply those units by the other
known input facts to build their product. The product equals itself
times the output fact by the gate law. Remove the inputs one at a
time using their units, keeping the output. The largest term has size b+1.
Thus ordinary propagation
eventually succeeds with constant support and up to depth+1 solves.
That bound is far too large. At the other extreme, a whole affine
binary circuit needs only one solve with k=1, by adding gate equations.
Mixed layers of affine gates can therefore collapse in one round,
with another round per layer of nonlinear gates plus a constant factor
for feeding their results forward. A clean direct path-sum algorithm
also handles affine circuits by powering a triangular matrix with
O(log² T) space. No catalytic advantage follows.

**Transfer target:** prove a uniform generator with
R k² log² T = O(T^(1/2−ε)) and guaranteed output coverage, or find an
obstruction to this stronger route. Nothing in the rank lemma gives
coverage. This is a sufficient bound on a real discovery procedure,
not a necessary resource law for arbitrary simulators.

## 2 · Exact separation on a fast multitape source

Take n=h+1 base bits. For each interval [i,j], form the gate on
[i,j−1] and [i+1,j]. Output [0,h]. Two tapes can stream overlapping
pairs into the next shorter row, rewind and swap roles. The machine
takes Θ(n²) steps with delimiters and sweeps. Use the natural interval
circuit for these checks. The construction concerns this encoding.
It does not require an arbitrary simulator to preserve that circuit.

### XOR needs exactly n live facts in method A

Fix any real input. On a single XOR triangle any two wires determine
the third, but neither a single label nor the empty product forces
a second label. Thus two distinct, nonzero equivalent patterns fix
at least two labels each. Any path from the correct apex fact to 1
uses only true patterns. A move losing a demanded fact either drops
a fixed base fact or leaves both other vertices of a triangle present.
The latter includes swapping one pair for another, without holding
three. A context using some of the same variables cannot weaken this
requirement.

Trace just the demands from the apex. Ignore unneeded additions.
When a demand disappears, replace it by the two remaining vertices.
At most one can disappear in such a step. Stop as soon as the traced
set includes a base vertex, before dropping any base demand. This
must happen on the way to the empty product. If a base fact had
been introduced earlier outside the trace, it counts at this first
use. The trace never exceeds the support of the current product.

Here is a geometric invariant that also covers backward reasoning.
Give [i,j] coordinates (i,h−j). Elementary triangles have vertices
(x,y),(x+1,y),(x,y+1). Close the current demands under completing a
triangle from any two corners. This closure contains every previously
demanded vertex, by induction on replacements. The visited vertices
form a connected set by triangle adjacency and now connect the apex
to the base.

Cover m demanded vertices by singleton triangles. A triangle
x≥a, y≥b, x+y≤c has cost c−a−b+1 and is closed under completion,
since each defining extremum of a unit triangle occurs at least
twice. Merge any two covering triangles that overlap or have adjacent
points, taking the smallest triangle of this form containing both.
The new cost is at most their sum. To see this, a triangle of side
s=c−a−b is a translate of the side-s unit simplex. Two meeting
triangles have a containing triangle of side at most s₁+s₂:
if c₁ is larger, the two decreases in the coordinate minima from
triangle 1 are bounded in sum by s₂ using a shared point. For
adjacent points add at most one, since the sum of the positive
coordinate differences along an elementary edge is at most one.
When merging ends the union is closed, as no pair from different
pieces can complete a triangle. Every connected subset of the
closure therefore fits inside a single triangle of cost ≤ m.
Containing (0,0) and a point of sum h costs at least h+1.

This proves the lower bound, without assuming a one-way schedule.
It is sharp. Load the base. From left to right turn each pair
(left,right) into (parent,right). This is a valid two-product
equality for the actual labels by XOR invertibility. Repeat on the
shortened row, retaining the rightmost fact from each row. The
result is the entire right boundary. To erase the shortest remaining
non-apex interval [a,h], regenerate the shorter boundary [a+1,h]
from its base and reverse the conversion of [a,h]. For a=h just
erase the base unit. Each regeneration occupies exactly the places
already freed. The maximum is n. The audit checks literal exchanges
through n=6 and again at 32.

| h | States connected to 1 at cap h | Apex reachable at cap h+1 |
|---:|---:|---|
| 1 | 3 | yes |
| 2 | 15 | yes |
| 3 | 117 | yes |
| 4 | 1,295 | yes |
| 5 | 18,905 | yes |

These counts use the true component, indexing by the support alone.
Each support has exactly one true assignment. The local census found
24 distinct nontrivial unordered pairs of equivalent nonempty XOR
patterns across the table, all respecting the two-corner rule. The
audit separately reconstructs the upper path. Reaching width n in
this language has no implication for other representations.

**Method B escapes immediately.** With one variable per bit the local
gate equation is parent + left + right = 0. The input units and
these equations have a triangular unique solution. Removing the
apex equation leaves its bit undetermined. The direct method is
even simpler. The coefficient of x_i is that of z^i in (1+z)^h.
Over GF(2), binary expansion of h factors this as a product of
(1+z^(2^j)) for its set bits j. Select precisely the submasks of h.
This requires one sequential pass, n bit tests of O(log n) work,
2^popcount(h) selected inputs and O(log n) clean bits. With one
dirty bit, XOR its value into the accumulator, toggle it by the
selected input, XOR again, then undo. That produces the same parity
and restores after every term. The direct clean XOR is cheaper.

### AND lets one fact certify many earlier values

A one at [i,j] forces ones on both subintervals. A zero on either
subinterval forces zero above. Each implication permits toggling the
consequence in a product that retains its premise. Along a directed
chain of length l one can toggle the end while keeping the start.
Toggle the midpoint, toggle the end from there and untoggle the
midpoint. Bisect until one edge remains. This uses at most
ceil(log₂ l)+1 additional facts and O(l^log₂ 3) moves. Do not use
the reverse implication from a zero parent to a specified child.

For a zero input, choose the first such position and follow a chain
to the apex, erasing the original unit afterwards. For all ones,
start with [0,0]. To grow [0,j−1] to [0,j], keep that old prefix
and insert [j,j]. For k from j−1 down to 0, extract [k,j−1] from
the prefix along its right-child chain (at k=0 it is already held).
With this left input known one, exchange [k+1,j] for [k,j]. Undo
the extraction. Finally [0,j] implies the old prefix so erase it.
All operations are local equalities in context, including erasure.
The prefix compresses access to an entire overlap. No subinterval
list is retained.

The support is O(log n), with O(log² n) bits for explicit indices
and recursion. There are O(n²) exchanges and at most two chain
toggles per exchange, hence O(n^(2+log₂ 3)) logical moves. Scanning
the live facts and stack can add polylogarithmic cost. All source
values can be read in one initial scan and subsequently regenerated
as needed in at most O(n) travel per request. At n=32, all ones used
8 facts and 42,409 moves. One zero at position 13 used 7 and 213.
All 19 nontrivial local AND pattern pairs with nonempty truth
columns were counted. Each applied move was separately checked on
every row of its gate. The direct solution is simply a base AND in
one pass. The compact proof demonstrates reuse, with no direct win.

## 3 · Stronger method on the unchanged S5 law

Ask whether all parity equations involving only one complete wire
per term, jointly across the whole computation, suffice. Take wires
to be a whole group state or a bit. Use separate input constraints.
At the final cell add the four local rows for two incoming heads p,r
and both incoming bits. This formal sum has zero mass and zero on
every incoming one-wire indicator. Choose the heads so that one of
them forces the written bit and the other permits both. Then exactly
one of the two pairs changes its written bit. The sum alters the
final bit with no change to any incoming single-wire marginal.

| Direction | Heads p,r | Four outgoing (head,bit) labels |
|---|---|---|
| Left to right | 2, 0 | (39,0), (26,0), (33,0), (24,1) |
| Right to left | 0, 5 | (30,1), (9,1), (43,0), (23,1) |

At every other cell retain the exact run. At the last cell XOR in
the corresponding rectangle, and change the two outgoing unary
tables accordingly. All local unary parity identities still hold
because each is an identity on each contributing row and the
constant column is unchanged. Final wires go nowhere else. This is
a separating functional against the requested bit equation, for
either direction and any width with these unconditioned local tables.
It proves failure of one static solve at k=1. Substituting discovered
input values directly into every later gate would be additional work.
The four-term witness violates a joint incoming head-bit indicator,
so it gives no failure claim at k=2.

The [core](../moonshot_core/core_wall2_harness.py) is a permutation
on the 240 complete input pairs in either direction. Only 56 of
120 incoming heads forward and 82 reverse force the written bit.
The rectangle uses both kinds. We checked the whole oracle at every
input of widths 1 through 6 (126 runs). This verifies the location,
direction and flip of the final written bit against the complete
head and tape. No new full-core simulation or speed claim.

## Audit and next decision

    python3 -B -W error global_tableau.py --check
    python3 -B -W error global_tableau_audit.py

[Trace and exhaustive checks](global_tableau.py) · [Receipt](global_tableau.json)
· [Independent arithmetic and constructive replay](global_tableau_audit.py).
On all 62 triangular inputs through height 4 both dirty seeds returned
exactly. Erasing the bit at exit caused 62 failures in 124 runs.
The separate row test included height 5, checking 126 inputs including
the lost-equation control. Direct algorithms win on both special laws.
Verification tables and queues are outside the simulator. Hardware
and formal proof claims are outside this diagnostic.

The promising quantity is how often the verifier must **turn a derived
relation into a new premise**. Increasing support in a fixed representation
can miss a cancellation that costs one XOR. Measuring only the support
after each reset can hide the cost of keeping the prior solver alive.
A useful next test must address those two costs jointly for unrestricted
computation. Stop tuning the triangle and the one-wire system.

carrier: catalytic_tape
geometry: overlapping products of facts at arbitrary times
tape-native loop: XOR accumulator with bank, toggle by input, XOR again, restore
repro: python3 -B global_tableau.py --check
hardware dependency: none
