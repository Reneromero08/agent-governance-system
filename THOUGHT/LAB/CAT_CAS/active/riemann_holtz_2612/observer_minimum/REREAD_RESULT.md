# The cost of forgetting a bit at every sweep

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_source_frontier
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error reread_check.py --verify && python3 -B -W error reread_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** Selective reads can buy storage on
structured data. The adaptive mask saved no clean bits over storing a
sign directly. On the actual balanced S5 computation, even the smallest
peak payload among the eight width-128 runs was 144 bits vs 128 raw.
The result that transfers is a cumulative information bound on the
whole class of solvers that reproduce the ordered gate trace.

[Frozen plan](REREAD.md) at ac7eac652 · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_reread.py)
· [Replay](reread_check.py) · [Independent audit](reread_audit.py)
· [Receipt](reread_receipt.json). The graph's C-Wall 2 search returned
the [previous board card](../../../../_refactor/handoffs/KBQA-20261222022539.md)
and [global consistency work](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The docs index reported a refresh warning. We checked the actual
[one-cut proof](DAG_RESULT.md) and immutable transition source directly.

## 1 · A cumulative bound, including adaptive addresses

Let x be w independent uniform input bits and d arbitrary borrowed bits
initially uniform and independent of x. Correctness and exact return must
hold for every pair. Let t ≥ 2. Consider a deterministic solver producing
each sweep's ordered (incoming head, incoming bit) arguments internally.
The solver may do extra work and choose arbitrary read addresses as it
goes. It has at most s clean bits at each sweep boundary, including
control, head positions, stack lengths, persistent clocks and any
readable output or earlier log. No other channel brings information
across a cut. Source access returns one original bit per probe. Assign
all inter-sweep work to one side of each cut without overlap.

Let D_j count distinct source addresses read inside sweep j. An address
read in two sweeps counts once in each. With R the total number of
source accesses beyond the first visit to each input bit, we obtain

    E[R] ≥ sum over j=2..t of E[D_j] ≥ (t−1) max(0, w−s).

**Proof.** The first trace exposes the entire input, so every address
must have been visited by then. Fix a later sweep. Its incoming head
and the bits in visit order specify the full state at its logical start.
Each local step is bijective. From the outgoing head undo the nonlinear
XOR, then undo the selected group multiplication. Inverting earlier
sweeps recovers x uniquely. This uses the trace as a mathematical
witness and gives the solver no log.

Describe a run by its boundary state (s+d bits with padding) followed
by the answers to the first probe of each address in that sweep.
A decoder simulates the solver, infers the addresses, caches repeats
and recognizes the end of the sweep. For fixed state, the transcripts
are prefix-free even with adaptive stopping. The trace recovers x.
For fixed x, two different original seeds cannot reach the same state
as their identical continuation would have to restore both. Thus
the description identifies the whole pair. Summing the prefix weights
over all pairs gives E[2^(w−s−D_j)] ≤ 1. Convexity gives the claim.
The same argument charges a variable frontier by its self-delimiting
length, including all side information.

There is also a simultaneous tail bound. By convexity across sweeps,
E[2^(w−s−R/(t−1))] ≤ 1, so the probability that R is at most
(t−1)(w−s−a) is at most 2^(−a) for a positive a. No independence
between sweeps is assumed. The mean implies a worst-case witness.
The bound need not hold pointwise for every seed or input.

For **w=t=128**, a 64-bit total clean cap at the cuts costs at least
**8,128 extra bit reads in expectation**. For general balanced sweeps
s=o(w) forces at least (1−o(1))T extra probes. This allows linear work
in T and does not rule out a space breakthrough. It specifies a price
for this simulation strategy.

**Tight control.** For six identity sweeps retain s bits, using the
first retained value to choose which end supplies the other s−1.
When s=0 retain nothing. XOR omitted bits into distinct arbitrary
borrowed positions on pass one. Read those input coordinates on each
later pass, undo the XOR on the last pass. The cut has fixed control
for each prescribed pass and length. The data cost is exactly s bits,
plus counters during execution. For all 8,128 input/seed/length cases
the five later sweeps cost exactly 5(6−s) probes to 6−s distinct
addresses overall. Omitting cleanup left 7,680 incorrect banks.
Direct can skip the bank altogether. A final-answer-only identity
solver can simply copy input once. This counterexample blocks applying
the cumulative theorem to all algorithms or general multitape simulation.

## 2 · A selective encoding with exact local repair

Use one record per block of at most eight bits. After the gates, test
whether every bit differs from the original by the same sign. A raw
record costs one tag plus its width. A compact one costs two bits.
When reading raw, compare against source from the low index until
the first disagreement with the sign. A source block already loaded
for reconstruction or initialization also serves the comparison.
Only compact records need reconstruction. Extraction runs after all
sweeps and is fully charged.

For first live bit v, first source bit x and dirty bit d, store
c = v XOR d and set d' = d XOR x. On a compact read the sign is
c XOR d' = v XOR x. Reload the source, apply the sign to every bit
and undo the dirty XOR with x. A raw record leaves its seed alone.
This invariant covers each pop, push, reversal and final extraction.
It needs no clean seed snapshot. A direct record stores v XOR x.
By induction both methods make identical encoding decisions, probes
and gates. Direct eliminates the dirty accesses on every input.
Borrowing one bit per block also costs linear space itself.

All 3,068 width 1–9 cases with every input and bank passed, covering
218,100 gate calls, 226 switches to compact and 218 back to raw.
Breaking the sign calculation corrupted 1,118 answers. Leaving out
repair damaged 1,136 banks, with all answers still correct. The test
compares actual input address logs and every gate's arguments, then
checks the full final answer and bank separately.

## 3 · Held-out transfer

Each row covers eight new input/seed pairs. Peaks are per run and
were identical within each width. Counts at right sum across the eight.
Matched direct used exactly the same clean budget as the masked solver.

| w | Raw clean | Stack peak | Selective clean | Dirty | Compact / blocks | Extra reads | Of which failed tests |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 54 | 9 | 103 | 1 | 0 / 64 | 164 | 164 |
| 16 | 68 | 18 | 120 | 2 | 0 / 256 | 725 | 725 |
| 32 | 90 | 36 | 146 | 4 | 11 / 1,024 | 3,032 | 2,856 |
| 64 | 128 | 72 | 190 | 8 | 38 / 4,096 | 12,215 | 11,623 |
| 128 | 198 | 144 | 270 | 16 | 124 / 16,384 | 49,221 | 47,253 |

At width 128 each implementation visits 16,384 gates per run. Raw
reads the 128 input bits once. Selective adds 6,086–6,236 reads.
Across the 40 held runs, 173 of 21,824 blocks qualified. The 65,357
extra probes split into 1,384 reconstruction reads and 63,973 test
reads. Of those test reads, 62,621 purchased no compression. Counting
different reread addresses only once per run gives 1,829 overall.
Exactly 11 completed rows were smaller than raw, all at width 32.
Every run hit an all-raw peak. Even perfect matches would cost two
bits per eight, ruling out sublinear scaling for this fixed encoding.

**Positive control.** Toggle only the first bit of each 32-bit group
per sweep. At width 128 the stack peak fell to 60 bits and clean space
to 186, costing 16,384 extra probes per run. Plain signs did the same
with no borrowing. A direct solver knowing the rule obtains each
incoming bit from its source and the parity of the pass at the toggled
positions. It uses no row storage, logarithmic counters and the same
16,512 total reads including final extraction. The audit implements
this formula and materializes rows only to cross-check pricing.

### Accounting and verification

These are packed algorithmic budgets. With n=ceil(w/8), two opposing
stacks share an arena. Pop before pushing and exchange ends each sweep.
The meter tracks their combined live record bits, including transient
mixtures. A fixed reservation of w+n bits suffices. It would forfeit
the positive control's live-space saving. For each selective solver add
eight bit_length(max(w+n,t+1)) counters, two seven-bit heads, four
bytes of word scratch and 16 local bits. The mask adds n borrowed
bits, one dirty read and write on packing and another pair on repair.
Every record is pushed and popped once. Each full match test inspects
at most eight bit positions. Source probes use random access, so no
physical seek time is inferred. Raw clean follows the prior budget of
w+6 bit_length(w)+22. The harness's raw meter counts only w+7.
Fixed S5 tables and read-only w-bit input are shared. Charge another
w+7 to all methods for a separate output sink if desired. Python
objects, the reference simulator, the external seed fixture and
verification logs are outside logical solver state. No runtime claim.

The [unaltered core harness](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
checked two additional cases at each size. Both raw and selective
were pruned. At width 128 the candidate meter charged 286 total bits.
Its fitted exponent 0.2328 reflects additive costs. The marginal
increase was 1.375 bits per unit of sqrt(T), versus 1 raw. From the
harness directory run
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_reread.py`.
The independent audit reconstructs full states from permutations and
recounts reads from the first unequal differences, without importing
the candidate or harness.

**Stop.** Further block tuning cannot separate these solvers. To avoid
the cumulative bound, a method could compute the required result without
reproducing a full input-identifying trace every sweep. No such shortcut
was established here.

OFF-FRAME for a complexity crossing.
