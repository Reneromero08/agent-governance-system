# An answer can leave while its information stays

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_output_retirement
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error retire_check.py --verify && python3 -B -W error retire_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 stays open.** At width 128 the adaptive solver
irrevocably emitted 778 of 1,485 answer bits before its last input
probe. Fixed order emitted 773. Both dirty seeds restored exactly.
The information needed for the remaining writes can still identify
the past. On every enumerated even S5 width, no pair of distinct
partial assignments to the same positions merged before completion.
Peak was 907 bits against direct 208 at width 128.

[Plan at ad6f734dd](RETIRE.md) · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_retire.py)
· [Checks](retire_check.py) · [Independent audit](retire_audit.py) · [Receipt](retire_receipt.json).

The [board predecessor](../../../../_refactor/handoffs/KBQA-20261222051858.md)
kept a reusable stream ready for arbitrary questions. Here an addressed
write-once sink removes obligations during execution. The solver never
reads the sink or obtains feedback from it. This applies the earlier
[clock rule](FORGET.md). The graph led to [global consistency](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The [changed endpoint study](CHANGED_RESULT.md) already tested no merging
on widths 6–12 and proved a last-probe bound with late rereads. Those
widths are replication. The adaptive live solver, multiplicity accounting
and order comparison address a different question. No hardware dependency.

## 1 · When can the distinction die?

Suppose every input bit must be read and is read once. The S5 full
answer has this property for exact one-pass computation because each
local transition is invertible. From its outgoing head and bit undo
the nonlinear flip, then invert the indicated generator. Undoing all
transitions recovers the input.

At a cut with r unread bits, grant release of every already constant
answer coordinate including head bits. Replace each constant column
by a blank and keep each varying truth column on the free subcube.
For Boolean outputs zeroing every all-one column implements this
exactly. A varying column cannot be identically zero. Restrictions
can turn a varying column into a constant, never the reverse.

A common configuration forces the same set U of unread addresses.
For any completion of one history the same replies can be given on
the other up to the first address where the two sets differ. There
one history would reread or the other would miss a mandatory probe.
For common U, the same configuration forces identical varying columns
and the same original dirty seed. Varying outputs must still be written
on every path from the cut. A different varying function or a constant
instead would require different future writes. Delaying a known write
cannot defeat this necessary condition.

For full input x let M(x) be the maximum multiplicity of its residual
among assignments fixing the complement of U, maximized over all
sets U of size r. Give each input and original dirty seed weight
1/(2^r M(x)). A configuration can receive total weight at most one.
Indeed its assignments share one class, each has at most 2^r
completions and just one seed can restore. Summing over all seeds
cancels the 2^d factor of d dirty bits. Hence for s clean bits

    2^s ≥ sum over x of 1/(2^r M(x)).

This bound charges all readable control state. It needs no fixed
probe order. It does not give a simulator for the class indices.

| Balanced width | Distinct residuals at two unread in prefix order | At one unread | Clean bits forced before last probe, any order |
|---:|---:|---:|---:|
| 4 | 4 | 8 | 3 |
| 6 | 16 | 32 | 5 |
| 8 | 64 | 128 | 7 |
| 10 | 256 | 512 | 9 |
| 12 | 1,024 | 2,048 | 11 |

Across 592,405 partial assignments with at least one free bit, every
class had multiplicity one within its cut. Thus every such cut forces
at least w−r clean bits. The independent replay needs only 30,944
oriented edges. For each fixed free axis, record which output bits rise
and which fall. Distinct assignments of all other inputs give distinct
signed masks. Equal residuals on a larger subcube would restrict to
equal signed masks on parallel edges by fixing all other free bits.
This gives a shorter certificate for the all-cut test. No extrapolation
of S5 edge uniqueness beyond the measured widths.

### Counterexamples and the role of order

OFF_MOONSHOT: analytic controls, no inference to unrestricted simulation.

Identity can stream immediately. In contrast output the parity p and
every xᵢ XOR p. Flipping j flips p and all transformed coordinates
except j. Their orientations recover p and every other input. The
same edge proof forces w−1 clean bits for any read-once order at
every width. The census checked both families at width eight. A
second pass suffices with logarithmic control for the parity family.
This is why a read-once obstruction cannot settle C-Wall 2.

**Adaptive order can change the space exponent in this model.**
Here is a constructive example of the injective streaming control.
Let m be a power of two. Input a log₂ m bit address j and m data bits
z. Output j, yⱼ=zⱼ and yᵢ=zᵢ XOR zⱼ for every other i. Each address
has a designated output slot. The map is invertible.

Read and emit j, then read zⱼ first. Emit it and keep just that bit
while scanning all other data once. Each new data bit immediately
settles its own output. A counter and j cost O(log m). After k other
bits are emitted, their 2^k histories with the same key really can
merge. The procedure takes linear work in the indexed bit model.
No borrowed bits are needed. Any existing bank can stay untouched.

For *any* globally fixed input order, choose j to name the last data
position read. Fix the address to this value even if some address bits
are queried late. Before that data probe no data output can have been
emitted because each still depends on the last bit. The 2^(m−1)
earlier data assignments require distinct configurations for a common
continuation. Restoration again cancels any dirty capacity. Even
outputting the header early gives no relief. This proves a linear
versus logarithmic separation for read-once access. The selector
is supplied by the problem structure. The result neither establishes
a catalytic advantage nor shows such a selector exists in S5.

## 2 · Irrevocable output in the core

Read the first w−2 bits once. Compute the four full answers for
the hypothetical remaining pairs with one reusable direct tape.
Release both prefix and work tape. Store four bits per output
coordinate. Emit constant columns and clear their values. For each
candidate next address count how many columns would remain live under
each reply. Choose the smaller worst count, lower address on ties.
Restrict to the observed reply and retire new constants. The remaining
entries are blank, identity or complement. They fit two bits each,
including the position bookkeeping. Repack from low to high in place.
The meter models packed fields. Python lists do not physically shrink.

For arbitrary original bit d, store each surviving pair f in the order
g(u)=f(u XOR d). Complementing both entries swaps a nonconstant pair.
On the final probe x, set D ← D XOR x and write g(D)=f(x). Apply the
same toggle again using the latched x, restoring d exactly. No copy
of d survives separately. The clean control stores f and indexes by x.
The fixed-order control always probes the lower address first.

All 2,044 balanced inputs at widths 2–10 passed for both seeds, clean,
fixed order and direct. The solver changed order on 880 words. Its
last write set was smaller on 652, larger on 147 and tied on 1,245.
A minimax choice need not win on the actual reply. Early writes were
corrupted in the sink on both seeded runs, flipping 35,444 output
bits altogether. Every later write and repair stayed identical.
Omitting orientation broke 2,044 of 4,088 answers. Omitting repair
damaged 2,044 banks with every answer still correct. These checks
show operational independence from the sink. They do not establish
loss of the information encoded indirectly by pending writes.

## 3 · Transfer, cost and stop

All 55 additional cases passed. The independent tuple implementation
reconstructed the answers, both possible counts at each probe choice,
the realized schedule statistics and fault totals. Last writes below
are totals over eleven words per width. Workspace is per execution.

| Width | Fixed last writes | Adaptive last writes | Direct bits | Clean adaptive bits | Dirty adaptive bits |
|---:|---:|---:|---:|---:|---:|
| 8 | 76 | 71 | 64 | 154 | 155 |
| 16 | 119 | 115 | 78 | 210 | 211 |
| 32 | 214 | 205 | 100 | 314 | 315 |
| 64 | 403 | 381 | 138 | 514 | 515 |
| 128 | 712 | 707 | 208 | 906 | 907 |

The choice changed on 26 words, improving 17 and worsening nine.
There were 1,479 last writes versus 1,524 fixed. At width 128 the
solver emitted 226 bits before the first of the two probes, then
552 more. All 1,485 outputs were still owed exactly once overall.

For n=w+7 and k=bit_length(max(n,t)), reserve 8k+48 driver bits for
indices, counts, group head, local entries, shifts and control. Add
one dirty bit when used. Peak adds w−2 prefix bits, w work bits and
4n table bits. The prefix and tape leave after construction. Restriction
then reduces 4n to 2n. At 128 the dirty peaks by phase are 907, 653,
383. Fixed order shares the clean reservation without scoring. Direct
uses w+6 bit_length(w)+32 including control and w+7 in the bare meter.
Even an ideal free table would leave the builder linear.

Both methods read w source bits and write n answer bits. The solver
initializes n entries and a w-bit work tape, loads four w-bit tapes,
performs 4wt transitions with four full n-bit transcriptions, scans
n entries for constants, makes 4n scoring tests, then scans n entries
twice for restriction and output. Each surviving pair reads the bank
once for orientation and once for indexing, plus two read/write toggles
per run. At 128 this is 65,536 transitions versus direct 16,384.
Input, law and write-only sink are common. The sink adapter assembles
the harness tuple outside the solver. No diagnostic tables or monitor
state are available to it. The unrestricted harness pruned scaling.

**Stop.** Dynamic retirement improves which answers are due when.
Here it gives no smaller peak, no catalytic separation and no fixed
power saving over sqrt(T) at T=w². The order example gives a sharper
criterion for future ideas. Require a cheaply discoverable decision
that makes many distinct histories share the very same remaining work
before the peak, including the cost of finding it. Merely counting
settled answers cannot demonstrate that.

Replay the two commands above beside this file. From moonshot_core
run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_retire.py`.

OFF-FRAME for a complexity crossing.
