# Which previous writes does one answer need?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_cones
CORE_TARGET: general multitape simulation, balanced S5 and coupled S5
BRANCH_STATUS: OPEN
OFF_MOONSHOT: theoretical transfer and differential verification only
Research-Gate: diagnostic transcript discovery and directed replay
REPRO: python3 -B -W error global_cones.py --check

## Fixed question

Read the board, graph and gate. Recheck the [CatOS question](../../../../_refactor/handoffs/CATOS-20261226012601.md)
against the one-writable-head theorem used in Stage N26. Predict that
every unmodified balanced S5 input admits a uniform sub-square-root
space simulation, including any specified final bit. Charge its full
streamed output separately from a materialized tuple. Reject the
transfer if it needs a second writable head, cap-dependent initial
contents or a free selector. No inference from a finite slope.

For several tapes, divide time into fixed chunks, guess and verify
controllers and the ranges actually read. Trace only earlier chunks
whose writes can affect one check. Predict that the maximum number
K of initial blocks meeting any such backward cone can replace the
size of an undirected component. Require an explicit procedure to
find a valid history or signal overflow without advice. Count the
whole register pool, stack, unknown addresses, precision, local work,
time, all rereads and exact return for every seed. Compare direct
simulation, Williams, and the same computation with clean registers.
Find a growing connected example and try to force a large cone.
A restricted result cannot establish the general goal.

One bounded theory audit. Compare all balanced inputs through width
seven and both registered trials at every core size. Reserve widths
11, 19 and 37 with seed 260217. Scramble a turn. Check both other
immutable families on every registered trial. For coupled S5 also
use all pairs through width three and reserve widths 13, 23 and
43 with seed 260218. Check every event and checkpoint against direct
execution, including insufficient capacity. Try forged ranges, missing
dependencies and altered transitions. Independently enumerate small
candidate transcripts, and exercise the interpolation order on all
seeds of a tiny field example with changing support. No parameter
tuning, benchmark promotion or modification of the harness.

## Result

**The original balanced S5 question has a sub-square-root upper bound
for the answer, including each bit of the final row.** Its source has
one writable head. The [one-head theorem](https://github.com/openai/math/blob/main/preprints/Simulating-One-Tape-Time-in-Two-Fifths-Power-Space-September-25-2026/article.pdf)
gives O(T^(2/5) polylog T) total work bits. No catalytic advantage
is required. The simulator can be extremely slow. The Python check
runs the source reduction. The asymptotic simulation is a proof.

**For several heads we obtain a conditional construction and a
limit on it.** Paying for the earlier blocks needed by a single check
can be much cheaper than paying for an entire connected component.
The schedule and this dependence can be discovered together. Even
with arbitrary times and individually chosen cell messages, the
resulting budget still reaches Ω(√T) on a pair of sweeping tapes.
This is a limit of the representation. The [general goal](GLOBAL_CONSISTENCY_GOAL.md)
stays open.

### 1. Correct the comparison first

The graph search found no useful one-tape transfer. Direct inspection
found Family 137 already cited by [N26](../../../baselines/b09_catalytic_register_records/n_stages/n26_asymmetric_reversal_multitape/FINDINGS_N26_ASYMMETRIC_REVERSAL_MULTITAPE.md#L138).
[N44](../../../baselines/b09_catalytic_register_records/n_stages/n44_axis14_mesoscopic_carry_and_nonoblivious_reversals_wall2/FINDINGS_N44_AXIS14_MESOSCOPIC_CARRY_AND_NONOBLIVIOUS_REVERSALS.md#L87)
lists the alternating machine among survivors of its particular methods.
That description cannot be extended to all space simulations.
[Our earlier band comparison](GLOBAL_BANDS.md#result) left the unchanged
rule open. The one-head result settles the exponent question for that
rule on a square band. The [CatOS quotient obstruction](../../../../_refactor/handoffs/CATOS-20261226012601.md)
still applies to its specified acyclic quotients.

I checked Theorem 1, Lemmas 2–9 and the scope of Proposition 11 in
[OpenAI's preprint](https://github.com/openai/math/blob/main/preprints/Simulating-One-Tape-Time-in-Two-Fifths-Power-Space-September-25-2026/article.pdf),
SHA-256 `873c9e2790a66c536fc6d38ab9005c177e2c64d0303b25f214a19a552398daff`.
The [formalization scope](https://github.com/openai/math/blob/main/lean/docs/137.md)
specifies the capped outcome. I did not rebuild Lean. Everything below
about several writable heads and directed checks is a separate argument.
For a general multitape decider with T≥n, [Williams](https://arxiv.org/abs/2502.17779)
gives O(√(T log T)) space. This remains the unrestricted comparator.

Take the [actual S5 rules](../moonshot_core/core_wall2_harness.py#L153)
on a w-bit row, with b sweeps and a public index i. Use one writable
track with each cell marked statically for first, last and selected
position. The symbols outside the row are blank. A read-only head
advances one cell per completed sweep on a virtual string with a
last marker at b−1. Start at zero. Keep the permutation, direction
and one selected bit in finite control. On each step use the physical
cell rule, keep its markers, and replace the saved bit on the selected
write. At the end of a nonfinal sweep reverse and remain on the
endpoint. The next transition reads the new value there. On the last
write halt with the new permutation and the saved bit.

Induction in physical visit order gives exactly wb steps. For the
all-forward version return silently to the first marker after each
nonfinal sweep, adding (b−1)(w−1) moves. The first marker lets the
next pass start immediately. The cap is at least two. The initial
symbols depend on the public row, i and b, independently of any
trial cap. Signed addresses, off-path queries and all markers are
handled by endmarked input rescans and O(log(wb+2)) bits at the stated
cap. There is no physical copy of the marked row in simulator space.
This meets the fixed-program, fixed-origin, unit-speed assumptions.
The result for the balanced case b=w has the promised exponent.
For any fixed ε strictly between zero and 1/10 the logarithms fit
inside O(T^(1/2−ε)).

This also answers the [zero-residual seam question](GLOBAL_SEAM.md).
By forward substitution the requested seam head is the physical
head after the corresponding sweep. Stop at that sweep. Even a
read-only residual sequence can be added modulo 120 at turns by a
second read-only head. Zero needs no auxiliary sequence. This does
not expose the entire solution simultaneously in borrowed registers.
For arbitrary aspect ratio the bound is O((wb)^(2/5) polylog(wb)).
A fixed power saving over b follows for w=O(b^(3/2−δ)), δ>0.
There is no such conclusion here for all w.

One invocation returns the permutation as well as one bit. Run w
invocations and stream the permutation once and every row bit, with
one counter and reused space. In contrast the Python tuple must
materialize at least w bits. The direct rolling solver uses w+O(log T)
bits and O(T) source operations for the entire row. If output itself
is charged as retained space, w=√T already precludes a saving there.
No measured crossing or practical speedup is claimed.

### 2. A directed test for several writable tapes

Fix a deterministic machine with a constant number of unit-speed
heads on separate writable tapes, finite alphabets, read-only access
as above and a supplied horizon T. Halting is absorbing. Denote by
O~ a bound suppressing fixed powers of log(T+2). Choose positive
integers B,L,q,K at most polynomial in T, with q≤L.

* Split time into chunks of B steps, the last possibly shorter. An
  epoch has L chunks except possibly the last. Use fixed aligned
  B-cell blocks on each tape and bound positions by the cap.
* Each record gives the exit controller including positions and
  the minimum and maximum address **read** on each writable tape
  during the chunk. The last move does not read its destination.
  Unit speed makes the read set exactly an interval. Treat unchanged
  values as rewritten. All records have O(log T) bits. Any additional
  O(log T) control field must have a uniform local update. This
  covers the reversal count and clock in the coupled test.
* Given a prefix, draw a directed edge from the previous writer
  chunk to the next reader chunk of each cell within this epoch.
  For one check take the chunk and its ancestors. Equivalently
  close backwards under any earlier range overlap. Intervening
  accesses to the same cell connect each earlier overlap to the
  later one. Compute this closure by a descending scan with L marks.
  Its support consists of all tape/block names touched in the
  closure. K bounds the maximum support **per check**, on the real
  trace. The machine receives no trace, ranges, graph or name lists.

**Conditional upper bound.** Let E=ceil(T/(BL)). A deterministic
procedure gives the exact answer or a distinct capacity failure in

    O~(KB + L + E(ceil(L/q) + q + K + 1)) work bits.        (1)

Capacity failure occurs precisely if the real maximum exceeds K.
In particular, for a fixed K take B and L of order T^(2/5), q of
order T^(1/5). More generally with K≤T^(1/4), let S=(TK)^(2/5),
L≈S, B≈S/K and q≈√S, rounded up. Then K≤√S and (1) is O~(S).
The support condition must hold at those scales. A fixed exponent
gain follows if K≤T^(1/4−δ) there for a fixed δ>0.

**Discovery.** Search positive parameters in increasing dyadic
budgets on the expression in (1), using integer counters and repeated
enumeration. It suffices to try B,L≤T and K up to the number of
blocks meeting the reachable tape intervals. No sorting table. Retry
only on capacity failure and reuse storage. This gives the bound for
the cheapest successful choice up to logarithms. Taking L=q=1,
B≈√T and K twice the number of writable tapes always works. Each
chunk then meets at most two aligned blocks per tape. One can also
switch to the general direct comparator. The claim is about total
space, without a time cutoff on this search.

### 3. Why no history or layout is free

Keep semantic words for each epoch-start block A_i and each prefix H
ending at a round of q chunks. Prefixes include the entry controller
and a failure flag. Every word has a fixed value on the input.
The first epoch starts from the initial symbols and controller. The
next epoch's start controller comes from the previous completed H.
The block words at that boundary are specified below. These are
dependencies for recursive evaluation, never a stored array.

For a candidate suffix Y of at most q records, form the extended
list Z from H and Y. Use canonical lengths and range checks. For
each new record compute its ordered support from Z. Reject any
malformed or oversized support. From just those epoch-start blocks,
replay the ancestor chunks in chronological order. Start each at
its proposed incoming controller. Trap any undeclared read before
it occurs. Check actual extrema, exit states and positions including
the clock. Earlier passes through unrelated cells are unnecessary.
Only previous writers can change a required symbol. An omitted
previous writer on a queried cell would be an ancestor by definition.

If every check passes, the earliest false record is impossible.
Its incoming controller is true. Every earlier chunk in its cone
receives the correct symbols by induction on last writers. Up to
a first attempt to leave the declared ranges the current simulation
is exact. Such an attempt rejects. A passing record therefore has
exactly the real exit and ranges. Conversely the real suffix passes
when it fits. This proves uniqueness, and proves that a capacity
failure cannot be hidden by an invented path with smaller ranges.

For a completed epoch, compute each next-block coordinate separately.
Find its final writer in Z and replay that check to obtain the cell.
For an untouched coordinate use its initial block. A failed history
propagates failure and supplies dummy blocks. There is no need to fit
the union of the supports for all output coordinates. Tape symbols
outside the reachable interval have fixed padding. All local functions
have a total default on malformed Boolean arguments. In particular
simulation never escapes the public accessor radius or loops beyond
the assigned chunk. Sorted names, the marked list, tape buffers,
local scratch and the input scanner fit in O~(KB+L) bits.

### 4. The important order of the recursive calls

A conventional replay that saved H across calls would invalidate (1).
Here is an extension of the homogeneous interpolation in Lemma 5 of
the [source preprint](https://github.com/openai/math/blob/main/preprints/Simulating-One-Tape-Time-in-Two-Fifths-Power-Space-September-25-2026/article.pdf).
Write aug(v)=(v,1). Encode ordinary words in bits and take sums and
products over a characteristic-two field. Let F be the canonical
failed history. For every requested coordinate including augmentation
use the identity on true arguments

    aug(next) = aug(F) +
        sum_Y [aug(append(H,Y)) − aug(F)] product_j P_j(H,Y,A).

The factors include syntax and incoming success. With no passing
suffix this returns F. With exactly one the two defaults cancel.
For each event j replace its predicate by

    P_j = sum_D P_{j,D}(H,Y,A_{D1},...,A_{DK}).

D lists K block names. Pad shorter lists canonically by repeating a
name. For an oversized cone every summand vanishes. Each summand
checks **inside its Boolean function** that D equals the sorted and
padded list computed from H,Y. It uses its explicit blocks for replay.
Only one tuple can contribute on Boolean arguments. The same rule
gives a coordinate of a checkpoint, with no suffix, a single sum
and one selector for its last writer or its untouched block. A dummy
case has one canonical tuple. Simple history projections require only
one child. The sum over D avoids an exponential number of multiplicative
tests. It also avoids treating a name decoded from a shifted register
as an actual address.

Let h be the history width and a the block width, so h=O~(L) and
a=O(B). Use fixed padding within each type. Extend a bit function by
summing over all Boolean assignments, multiplying the bit for that
assignment by one factor per input bit. For a one take z_i, for a
zero take z_star−z_i from that argument's augmented register.
The result is separately homogeneous in each argument. Use the same
construction for the append difference as a function of H and for
constants. With D and Y fixed the block dependence has joint degree
Ka. The product of at most q predicates and the append term has
degree (q+1)h in H, padding missing factors by the homogeneous
extension of one. Syntax can be folded into the first predicate.
Use the actual degree bound for shorter rounds or pad them. Tuple
sums do not increase either degree. The dedicated checkpoint formula
has H degree h and block degree Ka.

For a homogeneous polynomial of degree d, the leading coefficient
of f(u+s v) in s equals f(v). Obtain it by summing d+1 evaluations
against inverse products of pairwise sample differences. This follows
by Lagrange interpolation and holds at every baseline u. A field
larger than all these polynomial degrees uses O(log T) bits per
element. Lemma 2 gives uniform construction by successive quadratic
extensions. Field descriptions, sample enumeration and recomputed
weights use polylogarithmic space. No real precision, advice or
stored truth table is assumed.

Implement an operation which adds a requested scalar times the
true augmented word to one target, preserving all other slots.

1. For an outer sample s translate an H slot by s times its semantic
   child. **No suffix, tuple or Boolean assignment is live here.**
2. For each output coordinate and Y multiply its factors. For one
   factor enumerate D. Use a common inner sample r to translate K
   separate block slots by r times their respective semantic words.
   Repeated names still have separate slots. Evaluate the extended
   local predicate on the shifted H and the K shifted slots by brute
   force Boolean enumeration. Discard all lookup scratch. Reverse
   the K shifts, preserving only loop data and scalars. Interpolate
   at degree Ka, then sum over D. The factor now has true block
   arguments while H is still shifted. No enumeration of a Boolean
   H survives a recursive block call.
3. Accumulate the weighted product into the target. End the loops
   over coordinates, guesses and tuples. Reverse the outer shift.
   Interpolation in H gives exactly the displayed identity. Add its
   separate constant once. For a checkpoint use the single-factor
   version above. A projection uses just the outer interpolation.

Two history slots and K+1 block slots suffice. This uses their
**different** widths. A child may borrow all ancestor slots except
its own target and must restore them to their current values on
entry. Initial words add directly from input. Induction on epochs
and rounds now proves every translation and reversal for arbitrary
register contents. The field has a binary basis so every possible
bit pattern is covered. Use a clean zero output slot, count it, and
restore any borrowed workspace by the shifts above. The remaining
live stack and reusable scratch are charged clean. Alternatively all
registers may be clean for the identical asymptotic bound.

A dependency path within an epoch can follow at most ceil(L/q)
history edges with only short suspended frames. At most once can
it call an epoch-start block, holding O~(q+K) bits for the suffix,
tuple and counters. Such a block depends only on earlier epochs.
Checkpoint evaluation itself can retain K names on a descent to
the previous epoch's blocks, which is included once per boundary.
All vectors, Boolean assignments, index tables used locally and
the current guess fit in O~(KB+L). The base addresses are generated
by counters, including on failed guesses. These facts give (1).
This is a direct construction of the dependencies even though the
list of candidate tuples need not have polynomial length.

**Time.** All loops are finite. Tuple enumeration alone can cost
T^O(K) trials. Boolean extensions can take 2^O(h+Ka) terms per
lookup, with additional nested reevaluation. With U the actual bit
bound including the logarithms, a conservative time bound is
2^O(U) for the fixed deterministic terminating procedure on the
reachable input segment. A repeated complete configuration before
termination would loop. This counts input scans and restoration.
For ordinary endmarked input of length n>T include the input head
positions separately or restrict scans to the accessible prefix
when that suffices. Streaming m independently requested coordinates
multiplies time by at most m and needs a charged index. The reductions
here use polynomial input and output lengths in T.

### 5. A connected example and a counterexample for the whole cost rule

Compare [N31's component analysis](../../../baselines/b09_catalytic_register_records/n_stages/n31_shear_components_logrank_wall2/FINDINGS_N31_SHEAR_COMPONENTS_LOGRANK.md#L29).
Take m B-cell blocks per tape. A paired outward sweep visits
(i,i) for i=0,...,m−1. On return the second head waits on the last
cell for one chunk while the first rescans the last block. Visit
(i,i+1) for i=m−2 down to 0. Finally the first head waits at zero
as the second finishes block zero. Endpoints permit stays. The
undirected graph is connected on 2m names. Each return check
touches at most two forward pairs, hence at most four names even
at the two waits. This is an example of different accounting for
the same partition. A direct algorithm for a single pair of sweeps
can be cheaper. In contrast, let one head keep moving to fresh
blocks while the other returns to the same cells every chunk. The
last check then sees the entire chain.

**Can clever placement and extra cell records always fix this?**
Consider even more flexibility than (1). Partition time arbitrarily
into nonempty epochs and chunks inside them. Use the last-writer
edges within each epoch. Allow a chosen edge to be removed for the
price of one explicit cell message. Grant the choice of all these
cuts for free. Allow an unbounded supply of different block sizes.
Still charge for the distinct cells touched in the backward closure
of each check. Let N_e count chunks, C_e count removed cell edges
and D_e=N_e+C_e. The relevant budget S covers

* the largest closure in distinct cells and the largest D_e,
* the sum over epochs of √D_e.

These are generous lower estimates of the **template's cost formula**.
Its history stores at least D_e symbols up to constants. For R_e rounds
the path allowance charges their count plus the longest retained
round guess, at least R_e + D_e/R_e. This includes a variable
assignment of explicit records to rounds. It is a restriction on
how the simulator is priced. Compressed messages, cuts that require
no record, and different recursion paths need separate analysis.

**Claim.** Some two-tape motions require S=Ω(√T) for every such
partition and choice of cuts. Take T=p⁴ and w=p². The first head
sweeps w cells back and forth w times. The other sweeps p cells
back and forth. Stay a step at each turn so cells are read in
ascending and descending passes. Immutable endpoint tracks suffice.
Both heads can read and update jointly on every step. No values or
precomputed addresses are used to choose this example.

Write N and C for totals and E for the epoch count. Divide the
time line into the w monotone first-head passes. Intersect the
chunks with these strips for counting only. There are at most N+w
pieces. Short pieces of length below 2p account for at most 2p(N+w)
ticks. Within a single epoch and strip each long piece visits all
p secondary cells. Between two consecutive long pieces, each cell
gives a directed path through its successive accesses, even if short
pieces intervene. These p paths have disjoint **cell edges** even
when they share vertices. Thus breaking all links across the gap
costs at least p messages. The edge sets for different gaps are
disjoint. At most C/p gaps can be broken this way.

Group successive long pieces with a surviving path between each
consecutive pair. There are at most E+w+C/p groups. The final
chunk in each group has the whole group in its backward closure.
In that strip the first head visits a fresh cell on every tick,
so each group accounts for at most S long ticks. Consequently

    T ≤ 2p(N+w) + S(E+w+C/p).
    E ≤ S,      N+C = sum D_e ≤ √S sum √D_e ≤ S^(3/2).

If S=o(p²), every term on the right is o(p⁴). Equivalently for
S≤c p² the right side divided by p⁴ is bounded by
2c^(3/2)+2/p+c²+c+c^(5/2), below one for sufficiently small fixed
c and large p. This proves the claim. The one-chunk-per-epoch
choice with chunks of order √T matches it up to constants for
this pricing rule.

The obstruction even survives replacing the cell law by an easy
one. For instance, swap the two symbols and ask one final bit.
Trace that bit backwards through the known swaps with a time,
position and tape counter in O(log T) space. The syntactic cones
are unchanged. Hence this bound cannot exclude a general solution
which uses what the transitions actually compute. Stop optimizing
chunk sizes, static layouts or isolated cell messages in this model.

### 6. Replay and limits

<!-- EXTRA CHECK -->
After the primary replay, test the large-cone counterexample against
uneven times and explicit cuts. Predict at least p separate cell
handoffs must be cut to disconnect two complete visits to a bouncing
p-cell tape, even across short intervening chunks. Exhaust all subsets
of handoffs for p=4 through 8 with zero, one and two intervening
steps when a single p²-step strip allows them. Verify the counting
inequality with irregular cuts and epochs at p=4,7,9 on 24 partitions
each, seed 260219. This tests a proof bound only.
<!-- END EXTRA CHECK -->

[Code](global_cones.py) · [Receipt](global_cones.json) · from this
directory run `python3 -B -W error global_cones.py --check`. The runner
checks both fixed sections against their SHA-256 digests. It imports the
[unchanged harness](../moonshot_core/core_wall2_harness.py). It uses
dense references for differential testing and does not claim their
memory as the bound in (1).

| Check | Observation |
| --- | --- |
| Alternating S5 | 254 exhaustive rows, 10 registered and 3 reserved. All 2,101 marked projections matched the complete output. A corrupted second sweep changed 265 rows. |
| Forward turns | All 2,101 projections matched the independent wrapping loop, including the exact silent-return count. |
| Coupled S5 | All 95 cases matched both tapes, permutation and reversal count. Verified 743 chunks and 113 epochs. One fewer block forced refusal on each local check. Dropping ancestors broke 586 checks. |
| Complete support at the fixed scales | 689 of 743 checks reached all aligned blocks, including 210 of 228 at width 64. At that width B=L=36 so there were only four blocks. This count gives no asymptotic lower bound. |
| Wrapped TreeEval | 10 registered matches. Eight leaves, three-bit words and index wrap allow two rows of eight plus a loop counter. The level contributes only modulo 40. This argument requires the registered wrap. |
| Exhaustive two-cell example | 16,384 two-chunk histories across 16 inputs, each tried at three capacities. Exactly one survivor in 28 input/capacity pairs, zero in all 20 undersized pairs. At full capacity 240 wrong ranges with correct exits and 400 wrong exits with correct ranges were rejected. |
| Borrowed slots | 8 inputs × 65,536 four-slot assignments over GF(4). All 524,288 translations and reversals agreed. Replacing the homogeneous constant by literal one failed the augmentation in all 32,768 input and non-target cases. |
| Geometry | At m=64 the connected example used 128 names with at most four per check. The growing chain needed 65. Direct last-write closure and range closure agreed. |
| Unequal chunks | 3,376 subsets of cell cuts on thirteen gap examples. Minimum cuts equalled p throughout. The inequality held on 72 irregular runs with 18,249 chunks and 52,637 cuts. |

The coupled checks replay **candidates from a direct execution** at the fixed scales. Only the tiny example enumerates every
candidate. The interpolation test isolates one factored update with
two distinct support choices and a repeated slot name. It aggregates
the target-independent increments before trying every target value.
These checks test the ingredients separately. They do not implement
the full nested simulator at benchmark sizes. Neither a measured
speedup, a new Lean certification nor a general inclusion follows.

The next substantive question is whether a group of p evolving
symbols can be queried by its joint action on future observations
without holding p symbols or sending their p values separately.
The swap example shows why a negative test must use the transition
law. The charged construction must permit an arbitrary number of
rereads and handle a genuinely coupled nonlinear transition.
