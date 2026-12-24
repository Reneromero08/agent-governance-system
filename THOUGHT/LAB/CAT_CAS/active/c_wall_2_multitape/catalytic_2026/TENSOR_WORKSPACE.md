# Arithmetic tensor geometry and multitape workspace

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B tensor_workspace.py --check
MOONSHOT_BRANCH: tensor_workspace
CORE_TARGET: C-Wall 2, balanced_s5_pingpong and the general multitape simulation question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical transfer and finite certificate checks, no candidate solver
Research-Gate: diagnostic theory and falsification only. No optimization or speed claim.

## Fixed question and stop rule

Can an arithmetic tensor price constrain peak workspace when a deterministic
multitape machine changes its input access order? Compare with matrix rank
and direct counting on the very same executions. Charge moves, repeated reads,
control, addresses, work heads, clean cells and every dirty bit. Accept a
bridge only with a local construction from machine steps, including a
restored identity for all seeds. Drop any width-only linear inference if a
small serial machine realizes the same target. Reject a tensor advantage
if a joint elementary count matches or improves it.

One bounded check. Use the immutable balanced S5 oracle at even widths
4 through 16 (14 and 16 reserved as fresh checks of the derivation).
Use crossing equalities with 1, 2 and 3 bits per bank and 0, 1 or 2 dirty
bits. In the smallest nontrivial adaptive case reconstruct the tensor from
local records. Erase a dirty bit, omit routing or control, and compare
individual cuts with a joint count. Stop after this set regardless of
outcome. No tuning, hardware claim or change to the core oracle.

## First counterexample

Compare diagonally opposite n-bit strings in four consecutive input banks.
A single input head can make one forward scan per column, carrying two bits
and checking them, then rewind. Counters cost O(log n), even charging head
positions. There are O(n^2) input moves. Borrow d bits, complement them and
undo the complement on both verdicts. At fixed d the width stays logarithmic
while the two equality wires have positive linear price. Multiplying a
one-visit price by one copy of peak space cannot hold under unrestricted
rereads. The remaining question is what replaces it.

## Result

**A target price lower-bounds the communication budget across
visits, with a charge for adaptive order.** For one boundary with r crossings and fixed endpoints on
opposite sides, a clean capacity of c bits and d dirty bits satisfy

    log₂ rank(answer) ≤ r c + (r − 1)d.                      (1)

Here r is an exact common count. Below we handle data-dependent counts,
arbitrary placements, actual machine time and unrestricted rereads.
The first crossing cannot get even one extra bit from dirty capacity.
The inequality permits reuse on later crossings. It does not guarantee a
construction. A stronger direct count wins on diagonal equality.

### Machine and accounting

Use a deterministic, halting multitape decider at fixed public input size.
Take the 0/1 tensor A of a requested output event on independent input
blocks. One read-only input head sees one symbol per transition. A bank
is an owner of input coordinates, with its own local index x_i. Color
coordinates arbitrarily, keeping all copies of the same datum together.
No owner sees another's input. Public delimiters have fixed ownership.
All evolving work tapes move **with the simulation state** when the owner
changes. A mutable input must instead be copied or its updates charged.

For the fixed machine an upper bound W on different port states is

    |Q| · (product of clean tape alphabet sizes raised to allocated lengths)
        · 2^d · (product of all work-head position counts)
        · (number of possible next input addresses).

Use fixed containing intervals or charge their descriptions. Include stack
pointers, visited flags, pending symbols, loop indices, random-access
addresses, decision/output buffers, an observable clock and external
control if present. Charge any mutable advice. A write-only output cannot
be reread. A single selected bit can be latched in control at emission,
charging that latch and any position test. No free log or preprocessing.
Report clean and dirty storage separately. Write c = log₂ W − d for the
non-dirty capacity including overhead. A bit implementation rounds up.
At a physical cut between adjacent cells the landing address is fixed by
direction, so that factor can be dropped there. In fixed-tape binary space
S, head descriptions add O(log(S+2)) bits for fixed alphabets and tape
count. Include the input address separately wherever it varies.

With several simultaneous input heads, simulate a step by reading the
symbols in head order, storing their addresses, the phase and collected
symbols until committing the original update. This costs up to h input
accesses for h heads and O(h log(input length + 2) + h log|alphabet| +
log(h+1)) additional description bits. The general route bound below
applies to this serialization. The physical one-head movement corollary
does not. No claim equates a random access to one unit of physical travel.

### From steps to an arithmetic tensor

Put the initial dirty label z at u, the final dirty label z' at v.
On acceptance the full relation is exactly

    B(x,z,z') = A(x) [z = z'] = A ⊗ I_(2^d).                (2)

This uses correctness and exact return for every seed. Check rejection
with the complementary tensor too. If the machine starts or ends elsewhere,
include explicit transport of the seed or final label to its port
(a wire of size 2^d). In particular an input-dependent last owner cannot
silently move to v. At a fixed first owner use u there. The relation
projects away final clean garbage. For an alternative view keep z fixed
and project z' locally, which loses the identity credit.

Compress each accepting trajectory to its word w of consecutive owners.
For each switch e from i to j introduce an identity wire with W_e labels,
enough for the actual next configuration, including the next address if
ambiguous. W_e can be bounded uniformly by W. Physical visit durations
need no labels unless observable. Repeated local reads are simulated
inside the visit. Returning to a previous owner is a fresh switch.
For each occurrence of i, run the deterministic transition on its local
input from the specified entry state until first exit or halt. Require
the prescribed exit state and owner, or the prescribed final outcome.
A nonterminating local attempt fails. Multiply all these predicates at i,
using the **same** x_i each time. Treat initial and final conditions locally.

Take the product over owners and sum over the wire labels. Every nonzero
term glues to a real run by induction over visits. Every real accepting
run provides exactly one such term. Thus

    B = sum over words w of B_w,    with disjoint 0/1 supports.

The local tables and the set of words are proof objects. Constructing or
storing them is not a proposed low-space simulation.

This is an arithmetic restriction, even with the pinned library's specific
image order. Begin with the product of identity wires. Add a local all-ones
vector for each owner's free labels (including its external dirty ports).
Single-site vectors of ones have price 1. Filter samples at each site by
its local predicate, then forget internal labels by summing the fibers of
the projection onto external labels. Each owner knows its part of that
projection. These are exactly the hypotheses of `IsSimulatedBy.ite`,
`of_sum_fiber` and `classOf_le`. No assumption of monotonicity for arbitrary
real matrices is needed. All word tensors have common external index sets
and partitions, including zero entries.

### The bound for adaptive execution

Choose one pinned arithmetic functional F, place owners at points, let
δ_ij be its wire distances and g its GHZ rate on the set of owners. Define

    P_w = sum over wires e in w of δ_ij log₂ W_e,
    L = log₂ F(A) + d δ_uv.

Include any endpoint transport in P_w. Omit zero targets or read log 0 as
minus infinity. For k nonempty words,

    L ≤ g log₂( sum_w 2^(P_w/g) ) ≤ max_w P_w + g log₂ k.    (3)

For g = 0 use the max bound directly. Multiplicativity, wire evaluation,
the local restriction and `apply_sum_le` give the max bound immediately.
The sharper first bound follows by expanding the Nth tensor power of B.
Group sequences of words by multiplicities m_w. A group of size M has
price at most M^g times 2^(sum m_w P_w). This is at most
(sum_w 2^(P_w/g))^(Ng) by the multinomial expansion. At most (N+1)^k
groups cost another factor (N+1)^(kg). Take Nth roots and let N grow
at fixed machine and input size. Owner legs are regrouped locally, so
the same g applies. This also proves the sharper inequality without
postulating direct-sum additivity.

For at most r switches, fixed u,v at the endpoints and maximum distance
Dmax, (3) gives L ≤ r Dmax (c+d) + g log₂ k. With p owners and fixed
start, k ≤ sum from j=0 to r of (p−1)^j. The word penalty is a proof
allowance for combining terms. It is not additional RAM or a license to
pick routes using outside knowledge. Adaptive control is already in W.
For p consecutive nonempty blocks scanned from the left, r ≤ p−1+2U,
where U counts repeated input-cell reads including transit. First visits
move the explored frontier right. Every leftward boundary crossing is a
reread and rightward crossings exceed leftward ones by at most p−1.
For general layouts use the actual switches, at most reads minus one.

### Two owners and arbitrary rereads

Over the rationals, each fixed crossing transcript is a rectangle after
grouping blocks on each side. Hence rank is at most the product of the
port alphabet sizes. The dirty identity multiplies rank by 2^d across
opposite ports, giving (1). This elementary specialization needs no
arithmetic theorem.

If r is only a maximum, pad accepting histories to exactly r alternating
crossings. After an early accepting halt carry the returned seed in one
of 2^d distinct padding states. Rejecting paths never contribute. This
is a proof device with its entire alphabet charged. Put the final label
at the side reached after r crossings. Starting on the left gives

    log₂ rank(A) + (r mod 2)d ≤ r log₂(W + 2^d).              (4)

Even r puts both ports on one side, so the local identity contributes
rank one. If all accepts end on the right, use the odd maximum. For a
fixed r there is no padding cost. There is no need to know r during execution.

At one physical cut a deterministic halting machine cannot repeat a
landing configuration on the same side, or it loops. Thus r ≤ 2W.
In particular log₂ rank(A) ≤ 2W log₂(W+2^d) even without a time bound.
This generally yields only a logarithmic bit lower bound in the log
rank. One must not use the simulated computation's T as a bound on
the simulator's reads.

## Four banks and the CatOS claim

Ask for the bit [x₀=x₂ and x₁=x₃] on n-bit banks. This event tensor
is the product of the two diagonal identity wires. Define

    D = δ₀₂ + δ₁₃,    M = max(δ₀₁+δ₂₃, δ₀₃+δ₁₂).

`hasNonTreeFunctional` gives a choice with D > M and hence g > 0.
A word using at most a bits on each horizontal edge and b on each
vertical edge, with a+b ≤ n, costs at most nM. These are **total**
log alphabet sizes per edge including all return trips. If other wires
including dirty endpoint transport cost at most d δ_uv + e beyond that,
(3) implies

    g log₂ k + e ≥ n(D − M).                               (5)

This is a positive exponential word bound for e=o(n). It depends on
the stated traffic caps. The pinned arithmetic result supplies neither
a numerical Euclidean gap nor g=1. In [CatOS v4.27](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v427_formal_theorems.lean#L62),
`target_ge` and `catalytic_bound` are fields. Its arithmetic conclusion
follows from those fields. Equation (3) derives a different inequality
from machine semantics. It does not instantiate those fields by fiat.

### A stronger elementary test on this target

Take cuts 01|23 and 03|12. Both flatten the target into permutation
matrices of order 2^(2n). Let C_i(w) be the sum of log₂ wire sizes across
cut i. Let h_i be 1 if the dirty ports are separated there, 0 otherwise.

For a word accepting N_w input/seed pairs the flattened matrix has rank
at least N_w / 2^((1−h_i)d). When ports are separated it is a partial
permutation. When co-located, at most 2^d seed entries correspond to a
single data pair, and distinct data pairs still have disjoint rows and
columns. Rank is at most 2^C_i(w) by fixing the crossing labels. Therefore

    2^(2n) ≤ sum_w 2^min_i(C_i(w) − h_i d).                (6)

The minimum belongs **inside** the sum. With only the four side wires
and the budget a+b ≤ n, the two cut capacities are at most 2b and 2a.
Even ignoring the dirty debit, (6) forces k ≥ 2^n. The two pure routes
(n,0) and (0,n) cover all seven cuts separately yet contribute at most
one data pair each. At n=60 the mixed-route bound is at least 2^60
words for this restricted deterministic representation. It is not a
bound on arbitrary coherent sums. Signed terms may cancel off the target
support and invalidate the partial-permutation argument. Uncounted route
selection, endpoint wires or extra communication also invalidate the caps.

### Even the word index must come from somewhere

With an actual machine we can avoid a free choice among k words. Group
the banks on each side of one cut. A side runs locally until it hands
off the whole configuration (including the next address), or halts.
Encode handoffs from an alphabet of size W and append a distinct end
marker. No local timing channel is available. On uniformly random
accepting data and seeds, let R_i count such handoffs.

For separated endpoints, two different accepted data/seed pairs cannot
have the same message list. Splicing the left history of one to the
right history of the other would accept a mismatch or return the wrong
seed. For co-located endpoints fix the seed first. This argument counts
the actual destination and all control. A transcript ending in the marker
cannot prefix another. For N equally likely distinct transcripts with
lengths l_j, sum (W+1)^(-l_j) ≤ 1 by the disjoint prefix intervals.
Convexity gives average length ≥ log_(W+1) N. Consequently

    (E[R_i]+1) log₂(W+1) ≥ 2n + h_i d.

Here u and v are the actual fixed start and finish. Include explicit
terminal transfers if that changes. Average the conditional inequality
over seeds for the co-located case. Each side step of the square crosses
one of the cuts, each diagonal step crosses two. Adding gives at least
4n + (h₁+h₂)d bits of expected coded traffic including both markers,
when counting diagonal traffic twice. Both expectations use the same
distribution. This is why changing branches for free is misleading.

## A physical time and workspace tradeoff

Use one input head starting at cell 1 and ending at 4n on acceptance,
on four consecutive n-bit blocks. Let H count possible work configurations
at a fixed physical crossing, excluding the input head position but
including every other head, the control and the d dirty bits. At the
boundary after t cells, m_t = min(t,4n−t) equality pairs are split.
Fix all unsplit pairs. There are exactly 2^(m_t+d) uniformly likely
accepting choices. Apply the preceding transcript argument and average
over the fixed values. Each unit head move crosses exactly one boundary.
Summing the 4n−1 inequalities uses sum m_t = 4n², giving

    (E[input moves] + 4n − 1) log₂(H+1) ≥ 4n² + (4n−1)d.   (7)

The same bound holds with worst-case moves or actual simulator steps
replacing the expectation. For other halting locations, a final
rightward sweep costs at most 4n−1 moves and a halt flag. With charged
binary work width S this yields an Ω(n²) product of (moves+n) and
(S+log(S+2)+1) for a fixed machine. This is a layout-specific input
movement bound. Two independently moving input heads could compare
opposite blocks in one pass with an offset. No such transfer is claimed
for a random-access simulator.

For fixed d the product order is attainable. Copy the first 2n symbols
to a clean work tape, rewind that head while holding the input head,
then compare through the second half. Public bank delimiters suffice.
This takes O(n) steps and O(n) cells. The logarithmic-space serial
counterexample trades away time. Neither method needs the dirty bank.

## Reproducible checks

Run `python3 -B tensor_workspace.py --check` here. The [certificate](tensor_workspace.json)
includes the [immutable oracle](../moonshot_core/core_wall2_harness.py)
digest, matrix digests and full trajectory-relation digests. This is a
pencil-and-paper derivation with finite executable checks. It has not
been formalized in Lean.

1. The [local contraction](tensor_workspace.py) chooses symbols bank by
   bank and retains identical labels on revisits. It reconstructs both
   verdicts, both dirty endpoints and the word with multiplicities.
   A separate direct walk feeds one bit per step. Both use the same
   transition law. A third check compares against the specified equality
   function and original seed independently of that law.
2. All 30,576 runs matched, covering every input and seed for n=1,2,3 and
   d=0,1,2. The first data bit XOR the disturbed low dirty bit controls
   an extra excursion. Both accepting orders occur. Removing the saved
   data bit at the first crossing admits false positives in all nine
   settings. Erasing the low dirty bit at the end preserves the answer
   but breaks half the returns for d>0. The code tests the seven-cut
   control, transcript injectivity and exact prefix sums at both joint
   cuts and every physical boundary. Address agreement is enforced by
   the recorded landing position or by the fixed physical cut direction.
3. For n=3,d=2 there are 16,384 runs, at most 58 symbol reads, 46
   rereads, 57 moves and 17 owner changes. The modeled ports have
   12 head positions × 3 columns × 4 phases × 8 data/verdict states
   × 4 seeds = 4,608 possible configurations (13 bits in a joint code).
   H = 384 at a fixed physical cut. Complementing and restoring add 2d
   single-bit flips, or two register operations. The start and finish
   maps are separate from the input steps. These fixed-size automata use
   n in the transition table. A uniform implementation must also store
   or recover n and implement counter operations. Standard binary counters
   cost O(log n) cells and O(log n) time per input step, plus sizing
   and dirty traversal. No host interpreter, transition table expansion,
   verification log or contraction memory is counted as a fast solver.
4. For S5 enumerate all inputs at t=w, rows indexed by the first half
   and columns by the second. Project the full core output to final tape
   bit zero. A nonzero minor mod 2 is nonzero over the rationals. The
   measured ranks give lower bounds for (1) and (4) with this output
   event. A full-output machine can be instrumented with a charged
   selected-bit latch. Distinct rows give the direct one-way comparator.

| Width | Source updates T | Inputs | GF(2) rank | Distinct rows | Non-dirty bits needed at one crossing |
|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 16 | 4 | 4 | 2 |
| 6 | 36 | 64 | 7 | 8 | 3 |
| 8 | 64 | 256 | 15 | 16 | 4 |
| 10 | 100 | 1,024 | 31 | 32 | 5 |
| 12 | 144 | 4,096 | 63 | 64 | 6 |
| 14 | 196 | 16,384 | 127 | 128 | 7 |
| 16 | 256 | 65,536 | 255 | 256 | 8 |

At one mandatory crossing the 256 rows require 256 distinct messages
per fixed seed, and exact return on the far side separates seeds as
well. At three mandatory crossings the rank bound only gives
3c+2d ≥ log₂ 255. For d=2 it forces c ≥ 2 whole bits. This is a lower
bound, not a two-bit algorithm. The [prior reprobe study](../../riemann_holtz_2612/observer_minimum/REPROBE_RESULT.md)
split after seven bits and allowed individual late probes. That differs
from crossing a contiguous half-tape boundary.

## Decision and provenance

Stop here. The bridge is a necessary condition. On this deterministic
crossing target the joint elementary count is stronger than the
qualitative arithmetic gap as a usable numerical certificate. On S5,
the direct one-way row count already attains the same integer bit bound.
The [global consistency study](PHASE_CANCELLATION.md) retrieved by the
AGS graph motivated testing one common witness. Its linear shift model
is separate. See the [research ledger](../moonshot_core/TREE_LEDGER.md)
for the unrestricted simulation target.

C-Wall 2 asks for an **upper** bound on the total space of a general
simulator. Equations (1)–(7) filter strategies. They give no simulation,
no asymptotic S5 rank law and no improvement to the square-root exponent.
In particular (7) charges simulator time, which the target permits to
grow. A meaningful next result would have to control repeated visits
without limiting simulator time by assumption, or construct a uniform
low-space schedule. Further tuning of a fixed four-bank example would
not establish either.

The [verification record](../../../../_refactor/abc_rh_437/README.md)
and [input manifest](../../../../_refactor/abc_rh_437/inputs.json)
pin the sources. The five source digests below matched the manifest at
inspection. The present proof reuses the underlying arithmetic machinery
and needs neither final number-theory statement as a premise.

- [Image](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/Lib/AsymptoticSpectrum/Tensor/Image.lean#L277) and [Classes](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/Lib/AsymptoticSpectrum/Tensor/Classes.lean#L233) give the simulation order.
- [Sums](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Seed/Tensor/Sums.lean#L163) covers local vectors. [Functional](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Seed/Tensor/Functional.lean#L228) gives wire prices and the sum bound at line 288.
- [Main](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Seed/Main.lean#L116) proves existence of the strict four-point gap.

carrier: catalytic_tape
geometry: owner changes, wire metrics and physical cut transcripts
tape-native loop: borrow, complement, select visit order, compare, restore and compare all bits
repro: python3 -B tensor_workspace.py --check
hardware dependency: none
