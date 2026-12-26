# How rarely can a proposal get a checkpoint right?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_mass
CORE_TARGET: general multitape simulation and all three immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: sufficient condition and counterexample to independent wire deletion
Research-Gate: diagnostic exact recovery and generator obstruction
REPRO: python3 -B -W error global_mass.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Counted implications](GLOBAL_FLOW.md)
· [History prediction](GLOBAL_CORRELATION.md) · [Physical checkpoints](wall2_bennett_williams_checkpoint_tm_attack/REPORT.md).
Can we dispense with a globally coherent predictor by allowing
unrelated distributions at sparse checkpoints? Seek exact deterministic
verification even when the right configuration has only 2^(−r) of
the weight. Require fully charged discovery, precision, calls to the
actual read-only input, halted and rejected cases, and restoration
for every external tape. Compare direct simulation and the same
algorithm with explicit saved configurations.

Predict that a polynomial fingerprint and local majority recover every
heavy configuration on a list, even with approximate positive counts.
Try removing the right configuration, forcing hash collisions and
letting different proposed bits come from different rows. Test whether
a uniform general-purpose proposal can be built by breaking internal
wires of a computation into independent guesses to reduce treewidth.
Falsifier is a T=Θ(w²) deterministic source forcing width plus
negative log hit probability Ω(w), regardless of the deletion set.
Compare input-dependent correlations and a clean re-encoding.

One theory test, no optimization. On a nonlinear five-letter grid
check all 625 inputs, every wire subset and every assignment at
2×2. At 3×3 use zero, ascending and all-four initial letters and
all masks of at most three deletions. Check a chain of three grids
at 2×2 on all inputs, 3×3 on those fresh controls. Audit active
masking and reversal on every binary four-bit word and mask against
the immutable S5 source. At all registered sizes and trials of the
three immutable cores, test the hit cost of forgetting the incoming
row before one more layer or step. Reject giving the proposal any
true checkpoint. Report direct winners and stop after these checks.

## Result

**One right row among exponentially many wrong ones can suffice.**
A proposal can be different at every selected time and on every
input. There is no requirement that two proposals evolve into one
another, predict the answer or agree on any other trajectory.
An explicit search below charges the description and the negative
logarithm of the probability of the right row. Only a verified
path from the actual input can return an answer.

This removes the requirement to construct one accurate predictor
of the entire history. It gives a different sufficient condition for
the [persistent goal](GLOBAL_CONSISTENCY_GOAL.md). Independent wire
deletion cannot meet it uniformly via the width budget below.
Changing coordinates solves the counterexample. Neither result
proves or disproves the general inclusion.

## 1 · Which checkpoints suffice?

Fix a deterministic multitape source on read-only x, horizon T≥2 at
least the input length, with halted states frozen. Use a constant
number of tapes, an indexed decision bit in control, fixed alphabet,
and uniformly accessible time and space limits. A final tape query
can instead be latched by a marked-cell track recording the last
write there, or handled by a final scan. Charge that source cost.
For output strings repeat per coordinate with a write-only sink.
All scratch, input positions, clean and dirty registers belong to
the configurations. The source for the inclusion has an ordinary
known starting configuration. A source independently proved correct
and restoring on every bank can use its zero start for evaluation.

Take prescribed times from zero through T with gaps at most G,
log₂ T ≤ G ≤ T, for example multiples of G plus T. At each internal
time suppose some description of ≤s bits specifies a positive
integer-weighted multiset of possible rows. Let L=poly(T) bound the
binary row length after canonical padding, s≥log₂ T. Assume

    weight(true row) / total weight ≥ 2^(−r)              (1)

for an integer r≥0. Only existence is needed for each x and time.
No such descriptions, path, seeds or correct probabilities are
given to the solver. The counting interface below is essential.
True starts are fixed directly, and the endpoint needs only the
answer. Never count a lucky guess of a single answer as (1).

**Even the whole work tape is optional.** For each one-head work
tape let P be the interval visited so far, including the current head,
and F an interval containing the current head and all later visits.
For a true witness take the exact suffix range. Record both intervals,
head, control and the contents only on P intersect F. Encode omitted
cells with canonical padding. Initial contents outside P are known.
The start may use an overestimate of F covering all possible cells.

On an edge require the simulation to stay in the old F, grow P
exactly, and use a new F contained in the old one. Check every
recorded successor symbol, all head positions, ranges and control.
A needed old cell is either recorded or untouched. This proves by
induction that any accepted chain is correct, even if a candidate
guesses an oversized F or reports arbitrary junk in unrelated buckets.
It also proves completeness with the actual intervals, since a unit
step head visits an interval. A fresh final decision edge must still
enforce the old F. This optional version tracks actual suffix visits,
including the first write, rather than claiming to solve semantic
liveness. It does not apply as stated to arbitrary random accesses.

## 2 · Isolating rare states without observing them

Take a prime p between 16 L 2^r and 32 L 2^r, found by trial
division (Bertrand's bound). For each a in the field tag the binary
word u with

    h_a(u) = Σ_{j=0}^{L−1} u_j a^j mod p.

For any heavy word u the average total weight of all *other* words
in its bucket is ≤ (L−1)/p times total weight. Each other word
collides at no more than L−1 roots of a nonzero polynomial.
For some a this contamination is < weight(u)/16. In that bucket
the same strict majority gives every bit of u. This remains true
if each of the two counts for that bit is independently overestimated
by a factor strictly below two, with zero kept exact.

Enumerate description, a and bucket value b. These O(s+r) bits
specify one candidate **jointly for all coordinates**, by comparing
counts of words in the bucket with the indicated bit set or clear.
Fix a tie convention. Empty or ambiguous buckets can yield spurious
rows, even mixtures occurring nowhere in the multiset. This is safe.
Searching all tags must include every heavy word, and the next
step verifies the returned bits as a single actual state. A description
changing separately for each bit would invalidate that last argument.

### One fully costed representation

A layered path generator of polynomial length uses O(s) bits to
name a vertex, has ≤2^O(s) port choices and emits a bit per designated
position. Paths have unit weight, parallel labeled edges count
separately, and multiplicity supplies integer weights. Allow empty
emissions by tracking location and requiring exactly L bits. Transitions
are interpreted in O(s) space with repeated access to the actual x.
Cap loops by the number of possible configurations, 2^O(s), charge
private simulated state and the input cursor, and give malformed
programs a fixed default. No live external bank is passed to a program.

Augment a vertex with position, running residue, power and one
queried bit. Counting reduces to the [positive path sum](GLOBAL_FLOW.md#2--deterministic-discovery-including-precision)
on O(s+r)-bit labels by bisection. More generally use a uniform
binary tree of depth O(log T), each node combining child labels
by a local predicate and summing over O(s)-bit indices. Assign
each output position to one leaf (fixed contiguous blocks with
local tags also work). Combine residues by addition, using absolute
powers at leaves. This includes bag assignments for a supplied
balanced tree decomposition with bounded alphabet, tested local
constraints and unique introduction of each output letter. All
label generation, decomposition navigation, descriptions and indices
must fit the budget. Nothing here constructs a cheap decomposition
from its width alone.

For either representation, let B=2^O(s+r) bound terms per sum at
a recursive node, N=poly(T) bound the number of nodes in one
unfolded product, including leaves. Round each nonnegative sum
and product upward, keeping p' = ceil(log₂(N(B+2)))+5 significant
bits. In units of 1+2^(1−p'), error exponents add under a product
plus one, and take a maximum plus at most B under a sequential sum.
The overestimate factor is at most (1+2^(1−p'))^(N(B+2)) < 2.
A product needs 2p' bits before rounding. Aligned sums keep a
nonzero-tail flag. Exponents for the counts need only logarithmic
space in N(log B+1) since positive counts are ≤ B^O(N).
All arithmetic, iterators and movement fit O((s+r) log T) bits,
2^O((s+r) log T) time. Other representations must supply the
same bucket counts with their own costs explicitly added.

## 3 · Deterministic selection, including the gap cost

For each final verdict try reachability in a graph whose layers are
these compact candidate names at the selected times. Test by bisecting
time and enumerating every middle name. Each check uses only its
endpoints and a logarithmic stack of names. A membership test may
ask for any row bit repeatedly, recomputing it from the same name.
There is no stored proposal list or implicit random tape.

A gap of g≤G steps can be checked in O(G) extra bits by ordinary
local simulation, with at most O(G) visited cells per tape. A
stronger alternative uses [Williams](https://arxiv.org/abs/2502.17779)
on a fixed O(G)-time auxiliary multitape decider. Give it virtual
input tracks of length O(G) with the window of radius G around
each proposed starting head, the actual read-only input window,
a unary clock with stop at g and marker tracks for query positions
and boundaries. A linear sweep initializes and centers each work
head. Copy the marked intervals and boundaries into aligned tracks
with head moves carrying the corresponding markers. Simulate the
segment with one extra unary clock step per transition. One query
tests one final symbol, control bit, boundary violation, final head
position or visit to a marked cell. A final scan still fits O(G).
An outer O(log T)-bit loop over all coordinates handles absolute
positions, unchanged cells outside the windows, range updates and
the successor comparison. Invalid headers and ranges fail.

Williams therefore needs O(√(G log(2G))) bits per query. Whenever
it reads the virtual input, suspend it, generate one letter from
a candidate or x, and resume it. The candidate routines cannot
invoke the suspended solver. Its input head and resets are charged.
This gives the uniform sufficient bound

    S = O((s+r) log T + √(G log(2G))) total workspace,
    time ≤ 2^O(S).

Time includes the prime search, all rejected names, segment and
coordinate checks, movement, nested regenerations, and precision.
There are 2^O(s+r) choices at each logarithmic search depth.
The virtual decider's simulation halts within its deterministic
configuration bound. The stacks for search, gap simulation and
counting add. The simulator is clean. External dirty bits are
untouched on every branch, including both answers and failure.
Actually executing a proposed physical machine instead incurs its
whole bank. Dense enumeration in the audit code measures none of
these workspace bounds.

For example G=⌈T^(2/3)⌉ and s+r=O(T^(1/3)) would give
O(T^(1/3) log T) space. These are **requirements**, not estimates
of achievable parameters. A literal checkpoint pays the live row
length in s. A uniform guess over all L bits pays L in r.
Taking G=T simply recovers the direct Williams bound. A predictor
that calls the desired simulator to fill every row is circular.

## 4 · Can an active dirty encoding supply the proposals?

A uniform way to get distinct paths for any deterministic computation
is to unroll it and retain clean history wires. For example a fixed
number of length-O(T) work arrays, head markers and finite control
allow each step to be evaluated by O(T) bounded fan-in Boolean gates.
A sweep selects the read symbols, applies the fixed transition and
updates the arrays. Generate time, location and gate indices with
O(log T) counters, retrieving actual input letters as needed. Compute
each gate into its own initially zero bit by reversible XOR, copy the
answer to a separate bit, then undo every gate in reverse. Thus a
polynomial-size permutation circuit suffices, with O(T²) logical
wires and gates. This intentionally expensive source gives no free
workspace to the simulator.

Pair every logical wire l with a pad u, storing (u,v) with l=u XOR v.
Initialize from blank v by XOR with u. Apply a logical reversible
gate locally. On a changed target with new logical value l' use
(u',v')=(u XOR l',u). This is invertible given the other controls.
Undo all pad changes during the reverse traversal. Keep a separate
unmasked output bit for the copy, then undo the initialization.
All D pad patterns give a common answer and are restored, and the
set of terminal rows with blank work and a specified answer has
exactly D elements. Here D is the number of pad patterns. Circuit
steps are permutations checked on paired coordinates with a bounded
number of named wire accesses. Physical traversal between gates,
if implemented, costs at most quadratic in circuit size times
counter overhead. Every logical and pad wire must then be charged.

Suppose at some boundary the [flow test](GLOBAL_FLOW.md) uses an
s-bit scanner with total lost-edge cost <D across the chain, with
the stated endpoints. The true image has D rows, and the symmetric
difference from the accepted set has size <D. Thus **more than half**
of all accepted rows are true image rows. Enumerate accepted words
with a layered path generator by guessing their symbols and running
the scanner. Project each accepted row back to its logical configuration
by XOR of adjacent pairs, emitting the designated configuration tracks.
Order these tracks in the physical scan order, or accumulate their
absolute-position tags. The result is a proposal satisfying (1) with
r=1 for every decoded checkpoint, even just below the strict exit
threshold. No agreement between proposals at successive boundaries
is needed. Compact scanners are still an assumption.

Conversely, on this paired layout an indexed generator of the
logical wire contents lets an exact scan compare each pair to its
expected XOR. In particular, for a fixed cut a small successful
lossy scanner itself supplies that generator with logarithmic stack
overhead via the bucket argument and a good tag. One short tag per
cut may be chosen existentially. The reachability search pays for
finding consistent logical checkpoints. This explains why simply
changing both shares supplies disjoint paths but **does not by
itself supply compression**. A decoder requiring the whole bank
would invalidate this transfer.

## 5 · A failure for independently cutting any set of wires

Here is a way to generate a proposal **without knowing the row**.
Delete chosen internal wires of the prefix circuit, replacing each
consumer's missing input by an independent uniform symbol. Retain
the actual public inputs and all remaining relations. Every replacement
assignment produces a single row. The true row occurs at least once.
One might hope to delete enough wires to make ordinary tree
decomposition cheap while retaining many correct assignments.
The next obstruction uses the probability of the true row, not
the number of missing wires.

Use a square of w horizontal registers and w vertical registers,
each a letter mod 5. Process rows in increasing order and columns
from left to right. At (i,j) update hᵢ and vⱼ. With f(x)=x³ mod 5
the pair becomes

    ( f(f(hᵢ)+f(vⱼ)),  f(f(hᵢ)+2f(vⱼ)) ).

The involution f conjugates the update to an invertible linear map.
In physical symbols the gate is nonlinear. Holding either letter
fixed, either output permutes the other letter. The proof below
uses only bijectivity along each individual direction for fixed
other input. It does not require this field or conjugacy.

A fixed multitape source copies both arrays, streams one horizontal
letter across the vertical tape, stores the new horizontal letter
and returns the vertical head for the next row. Boundary markers
control all loops. Repeat the square a second time and decide whether
Σᵢ f(hᵢ) f(vᵢ) vanishes mod 5. Each terminal coordinate matters for
some inputs because the pair updates permute the complete state.
Time is Θ(w²) with O(w) tape symbols and finite control. In the
latter half of the first square every array position has been
initialized and every one will be visited in the second square.
Include the active horizontal register. Any sequence with maximum
gap o(T) must have an internal checkpoint here. Suffix intervals
cannot omit that data. The checkpoint is for this source, even
though a different algorithm can compute the bit more directly.

At such a checkpoint let m≥floor(w/2) be the completed rows.
Include a partial next row if present. Delete arbitrary internal
horizontal and vertical wires in the computed prefix, including
wires to a partial row. Count R distinct horizontal tracks hit
and K distinct vertical tracks hit. Return moves are identity
transport and contracted in this circuit. The mask may depend
on x but must be fixed before the independent replacements.

**Concentration limit.** Fix all guesses except the last missing
letter on each hit horizontal track. Final horizontal letters on
these tracks determine the unfixed guesses top to bottom. In a
given row the vertical inputs come only from earlier rows. After
its last replacement the map to the stored horizontal letter
is a permutation. Thus each prescribed tuple has probability
5^(−R). Similarly fix all but the last vertical guess per hit
column and recover them left to right. Horizontal inputs depend
only on earlier columns. This gives 5^(−K). These two bounds
need not multiply. Even the most probable row satisfies

    mass ≤ 5^(−max(R,K)),    r ≥ max(R,K) log₂ 5.

**Width limit.** In the undirected graph of gates joined by retained
wires, at least m−R complete rows and w−K columns are untouched.
The union of each such row with each such column is connected.
These crosses pairwise intersect. In a tree decomposition the bags
meeting each connected cross form a subtree. Pairwise intersecting
subtrees of a tree share a node (root it and choose the deepest
of the nearest-to-root nodes). Its bag meets every cross, hence
meets all untouched rows or all untouched columns. Since rows
are disjoint and columns are disjoint within their own families,

    treewidth + 1 ≥ min(m−R, w−K) ≥ m−max(R,K).

If no cross remains the last lower bound is nonpositive. Therefore
**treewidth + 1 + r/log₂ 5 ≥ m** for every deletion set. A method
paying explicit bag width plus this rarity budget still pays Ω(√T).
This is a failure of the proposed sufficient budget. It is not
a lower bound on arbitrary counting, a different cut encoding,
direct computation or the operational minimum hash length.

**Two escapes.** Tying the two horizontal replacements to one
uniform letter on a zero 2×2 grid gives probability 1/5 instead
of 1/25. More generally a density ratio at most 2^a relative to
independent guesses buys at most a bits of negative log probability.
Computing the correct replacements would buy perfect concentration
but must be charged. Separately, in the f coordinates both full
squares are linear. One output coordinate is a sum of weighted
directed paths from initial letters. Add passing wires and a clock
to put all paths at a common polynomial length. Bisect by time and
sum products over intermediate wire indices modulo 5, using O(log T)
frames of O(log T) bits each. Generate the row-major schedule by
counters, reread each needed input letter, and accumulate the final
paired products one at a time. This gives O(log² T) clean bits
and 2^O(log² T) time on the very same source. The same method
can supply probability-one proposals. Direct evaluation wins.
This control is why the wire-deletion obstruction must stay local.

## 6 · Checks and limits

    python3 -B -W error global_mass.py --check

[Finite audit](global_mass.py) · [Receipt](global_mass.json) ·
[Immutable oracle](../moonshot_core/core_wall2_harness.py).
Frozen prefix through “Report direct winners and stop after these checks.”
has SHA-256 70f04edc84864b59be00370f1f7e9070c70d99448a7cbc6e852c97e385a5f976.
The graph index and board were checked before the test. The checkpoint
query returned a board maintenance hit. The actual comparison was
read in the earlier [block study](../../riemann_holtz_2612/observer_minimum/BLOCKLIFT_RESULT.md)
and the [storage experiment](wall2_bennett_williams_checkpoint_tm_attack/REPORT.md).

* All 810,000 2×2 assignments and 87,633 3×3 assignments obeyed the
  mass bound. It was tight for 4,375 of 10,000 and 159 of 897
  input-mask pairs respectively. Direct transformed and original
  coordinates agreed. Dense forward evaluation checked the coordinate
  law. It is not a space measurement of the recursive path sum.
* Three consecutive grids gave two internal checkpoints. The proposal
  for checkpoint j relaxed one horizontal wire per grid in the first
  j grids, starting from the actual input. It never took a true
  checkpoint as input. Across both layers 21,356 candidate names
  after deduplication gave 628 correct chains. Dropping the required
  second row rejected all 628. One tag base lost 14,087 distinct
  layer candidates across inputs. A three-way collision on the three
  one-hot rows proposed an absent all-zero row. Checking every edge
  is essential. The finite replay uses bases 1 and 2 with a prime
  larger than the binary word domain, so 2 can encode the whole
  small word. Counts are rounded up to three leading bits once
  before comparison. Neither this small encoding nor the explicit
  list demonstrates the general asymptotic bound.
* All 256 combinations of four-bit S5 tape and four-bit pad gave
  the oracle result, then restored the pad, logical input and head
  through the inverse. Omitting the inverse left 256 changed pads.
* For each immutable size and original random seed we replayed
  both registered trials to the complete oracle output. A separate
  **forgetting** proposal starts with a uniformly arbitrary incoming
  state one layer before midpoint, then applies one true layer. The
  balanced S5 sweep is bijective on all 120 heads and 2^w tapes by
  the local inverse. Thus the true midpoint mass is 1/(120·2^w)
  on every input. At w=128 that costs 135 whole rarity bits, even
  before discovery. A direct rolling row needs w+O(log w) bits.
* Coupled two-tape states include both heads, directions, reversal
  count and the two tapes. Before step t (zero based) give the
  counter range 0 through 4t and choose the other fields uniformly.
  For any target there are at most nine possible prior head pairs,
  four direction pairs and a unique prior head state and read tuple
  per head pair. Indeed the final head and written bits invert the
  two local S5 writes in reverse order, and the reversal increments
  determine the old counter. The measured numerator ranged from
  one to four over 120·4w²(4t+1)·2^(2w) possible predecessors.
  Thus the same proposal pays at least 2w bits. Direct rolling
  storage costs 2w+O(log w).
* The wrapped tree has only eight three-bit labels per layer. Its
  midpoint hit counts were 4 through 48 out of 2^24 possibilities,
  by independently enumerating four pairs of children. Direct
  two-row evaluation takes just 48 label bits plus O(log H)
  counters and constant-size node work. A small mass cost here
  cannot show an advantage. These 28 core executions test a
  specific proposal, not a general solver or a performance run.

**Decision.** Keep the independent-checkpoint reduction. Stop
independent wire deletion with explicit bag assignments and uniform
row replacement. A live next mechanism needs to **generate correlated
constraints** that preserve significant weight on the correct
intermediate state with cheap bucket counts. It must survive a
coordinate change available to the direct comparator. The general
question remains open.

carrier: catalytic_tape
geometry: separate checkpoint distributions and verified links
tape-native loop: couple logical and pad wires, extract, invert and compare
repro: python3 -B -W error global_mass.py --check
hardware dependency: none
