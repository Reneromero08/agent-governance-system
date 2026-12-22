# Recovering a discarded head can require every input bit

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: reversible_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error regen_check.py --verify && python3 -B -W error regen_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 stays open.** Any requested return head can be
regenerated exactly, starting with no retained input-dependent state.
The new method removes the separate saved list. Reaching the last head
still needs a linear number of temporary head slots in this construction.
At width 128 the full solver used 1,012 modeled bits against 1,460 in
the previous method and 208 in direct evaluation.

**Access theorem.** At infinitely many even widths, every deterministic
exact method with zero retained information has an input on which
answering the *first* return question requires reading every input bit.
A single pass with logarithmic space also suffices for that question.
This distinction between access and space is essential.

[Plan frozen at 5c6ca396c](REGEN.md) · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_regen.py)
· [Checks](regen_check.py) · [Independent audit](regen_audit.py) · [Receipt](regen_receipt.json).
The AGS graph returned the [prior handoff](../../../../_refactor/handoffs/KBQA-20261222041527.md)
and [global readout work](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The [previous scan bound](BUNDLE_RESULT.md) concerned synchronized
output. Here the question can be selected after preprocessing, with
arbitrary adaptive source access. Hardware dependency is none.

## 1 · Regenerate a relationship without saving the list

A pair is one outward and one reverse sweep. A relationship z_j is the
head at the end of pair j. Let a cursor move either way through the
immutable input. Its vector holds the head at that cut for each sweep
being reconstructed. At a column begin with the original source bit,
then process the sweeps oldest first. For generator g selected by the
incoming bit b and flip predicate f of that sweep, use the following rule.

| Cursor vs sweep | Head at current edge | Head at other edge | Bit passed to next layer |
|---|---|---|---|
| Aligned | p | q = p g | b XOR f(q) |
| Opposed | q | p = q g⁻¹ | b XOR f(q) |

The incoming bit is available from the previous layer. In both cases
the post-step head is known, so the update regenerates exactly the same
written bit. Induct first over layers within a column and then over
columns. At a turn the previous sweep's terminal head starts the next
sweep. Append one slot and walk back, reconstructing the old layers
in the opposite direction while advancing the new one. At each edge
check that adjacent turns agree and that the original head is identity
whenever back at the near edge. The last new head is the answer.
The solver uses no intermediate row, recursion, dirty bits or cached
results across requests. It does carry an input-dependent vector during
each request.

The single-layer law passed 960 orientation checks. All 115,200
two-layer combinations agreed, including both travel choices per layer.
Flipping on the wrong head broke 264 reverse cases. Using the forward
generator as its inverse broke 360. Across all 2,046 inputs through
width 10, full outputs and 8,876 separate descending cold requests
matched direct simulation. We compared 1,002,010 full-run crossings
and 1,792,448 cold crossings to the direct trace. Zeroing the new
sweep's incoming head caused 2,043 rejections and three unchanged
answers. The direct trace belongs solely to the test.

## 2 · What can be thrown away?

### Many possible questions, one chosen after preprocessing

Retain s configuration bits. Allow any one request at most r adaptive
binary source probes, even granting free computation. For k chosen
questions, let D be the number of distinct joint answers over all
inputs. From any fixed retained state simulate those k requests
independently, restarting each from that state. Their combined binary
decision tree has at most 2^(kr) leaves. Therefore

    s ≥ ceil(log₂ D) − kr.

No simultaneous-answer interface is assumed. We maximize over all
subsets, including the empty one, at widths 2 through 12, 14 and 16
with t=w. Every return head is a separate selectable question. Entries
are lower bounds in bits on preprocessed state, excluding query scratch.

| w | r=0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |
| 10 | 10 | 8 | 6 | 4 | 3 | 2 | 1 | 0 |
| 12 | 12 | 10 | 8 | 6 | 4 | 2 | 1 | 0 |
| 14 | 14 | 12 | 10 | 8 | 6 | 4 | 2 | 0 |
| 16 | 16 | 13 | 10 | 8 | 6 | 4 | 2 | 0 |

At w=16, heads 2, 6 and 8 gave 64,413 joint answers, versus 64,328
for the first three. Both round to 16 bits. Optimizing the subset
did not improve the integer bounds over prefixes at any tested width.
The last column is silent about whether seven reads suffice.

Constant answers need zero retained bits. For disjoint raw fields of
lengths b ≤ 7 the bound is exactly the sum of max(0,b−r). Select the
fields longer than r for the lower bound, and store only their excess
bits for the upper bound. On the reversible shift control the outward
sweep is identity and the reverse sweep swaps a one-bit head with
each bit. After pair j the head is source bit j in one-based order
for j ≤ floor(w/2). With zero probes the list needs floor(w/2) bits,
while one indexed probe needs zero retained data. This holds at all
widths. High joint diversity alone cannot rule out cheap regeneration.

### A stronger test for zero retained state on the actual S5 law

Consider only the event that the first return permutation maps symbol
0 to 0. If its number of accepting width-w inputs is odd, then some
input requires w distinct probes. Otherwise every accepting leaf of a
deterministic decision tree leaves at least one free bit and accounts
for an even number of inputs. This argument permits repeated probes
and input-dependent probe order. No input-dependent state is supplied.

Count parity without enumerating long inputs. After a forward prefix
track (p,h), where p is its forward head and h is the reverse generator
product of that prefix applied to symbol 0. Start at (identity,0).
For input b, let (q,v) be the outward update from p. Advance to
(q, R_v(h)), where R_v is the return generator. Prepending each new
factor gives exactly the return product in reverse order. At the end
the requested image is p(h). Thus parity evolves linearly over GF(2)
on 120 × 5 = 600 states by adding the two successor contributions.

Let A be the one-symbol parity operator, B=A², u the start vector and
L the event indicator. At width 2n the count modulo two is L B^n u.
Both forward propagation and an independent backward computation on
tuple permutations gave mask 27 at width 1,200. Its bit zero is set,
so L B^600 u = 1. The census confirmed the small even widths directly.

For completeness let V_j be the span of B^i u for i ≥ j. This
descending sequence stabilizes by j=600 since V_(j+1)=B V_j and
dimension is at most 600. L is nonzero on V_600, so it is nonzero on
every later tail. Every tail is spanned by its first 600 vectors,
since the first linear dependence makes the preceding span invariant.
Consequently **every block of 600 consecutive positive even widths**
contains a width with the full-probe requirement. The certificate
at width 1,200 is sufficient for the infinite conclusion. This does
not say that every width or every input has the property.

The earlier [return product](BUNDLE_RESULT.md) gives a matching w-read
upper bound for that first head with O(log w) total workspace. Our
general cursor deliberately uses two passes there. A single retained
event bit also answers this particular Boolean question immediately.
The proof neither forces large scratch space nor implies the final
answer must be obtained by querying this head.

## 3 · Peak during regeneration and full transfer

For pair j, start empty and walk 2j passes. At pass i (one-based)
replay i layers per column, including the new sweep. Total source
reads are 2jw, products and flip lookups are each wj(2j+1), and
there are j² boundary checks. For complete output at t=2j an extra
outward walk through all layers emits the row in order, adding w reads,
2jw products and flip lookups, and j checks. For odd t the last new
sweep itself emits the row. No output can be read back.

The solver initializes t slots to zero and uses one scalar head to
start each new layer. It charges 7t bits for the vector plus six
indices of bit length max(w,t), eight seven-bit registers including
inverse indices, and twelve control bits. For a cold request t=2j.
Four inverse searches cost 190 table comparisons per call. The common
group law, immutable input, write-only answer and test instruments
are separate. These are packed reservations, independent of Python
object sizes. Setup, replay and turn verification happen on each call.

All 55 extra full outputs (40 fresh and 15 fixed) matched the prior
bundle, direct and independent tuple replay. All 165 separate requests
for the first, middle and last heads agreed. The immutable harness also
tested two words at each size. At width 128 the cold costs were as follows.

| Requested pair | Peak bits | Source reads | Products | Checks |
|---:|---:|---:|---:|---:|
| 1 | 130 | 256 | 384 | 1 |
| 32 | 564 | 8,192 | 266,240 | 1,024 |
| 64 | 1,012 | 16,384 | 1,056,768 | 4,096 |

Full output costs, with the same packed direct baseline as the prior
study. The harness's bare baseline counts only w+7 bits.

| w | Cursor bits | Bundle bits | Direct bits | Cursor products | Bundle products | Direct products |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 148 | 176 | 64 | 352 | 228 | 64 |
| 16 | 210 | 266 | 78 | 2,432 | 1,416 | 256 |
| 32 | 328 | 440 | 100 | 17,920 | 9,744 | 1,024 |
| 64 | 558 | 782 | 138 | 137,216 | 71,712 | 4,096 |
| 128 | 1,012 | 1,460 | 208 | 1,073,152 | 548,928 | 16,384 |

At width 128 the cursor reads 16,512 source bits versus 8,320 for
the bundle and 128 for direct. Direct also reads and overwrites its
row 16,384 times at cell granularity. Removing the separate saved
list saved 448 modeled bits against the bundle. It still leaves one
temporary head per sweep and nearly doubles the products.

Run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_regen.py`
from the core directory. PRUNED_NO_SUB_SQRT_SCALING, marginal 7.0938
bits per unit sqrt(T). The explicit Θ(w) vector at t=w rules out
O(T^(1/2−epsilon)) for this implementation. A different schedule may
avoid this vector. No general multitape lower bound follows.
**Stop after three rounds.**

OFF-FRAME for a complexity crossing.
