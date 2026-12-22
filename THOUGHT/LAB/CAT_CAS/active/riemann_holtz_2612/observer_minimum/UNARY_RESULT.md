# A predictable write can still leave an unknown head

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: conditional_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error unary_check.py --verify && python3 -B -W error unary_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** Conditional writes saved symbols.
The largest live code still occupied w bits at every tested transfer
width. At width 128 the complete method used 307–308 modeled bits,
versus 208 direct. A family of inputs forces this encoder to keep
the entire first row at every width ≥ 2. The local scheduling search
also found no slot saving through width seven. That second result is
finite. There is no general lower bound here for arbitrary regeneration.

[Plan at 9a2354e7c](UNARY.md) · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_unary.py)
· [Checks](unary_check.py) · [Independent audit](unary_audit.py) · [Receipt](unary_receipt.json).
The [prior handoff](../../../../_refactor/handoffs/KBQA-20261222044318.md)
identified an exception to the [local pair theorem](PEBBLE_RESULT.md).
The AGS graph also points to [global readout consistency](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
Here the critical consistency condition is whether a later decoder
can identify a forced bit with just the information available to it.
No hardware dependency, borrowed bits or supplied schedule.

## 1 · The two rules cannot be used together at the same cell

Write a for the incoming head, p for the outgoing head, b for the old
bit and y for the written bit. The two generators are distinct, so
the two choices of b always give different p. For each fixed a there
are exactly two possibilities.

| Writes on b=0 and b=1 | What a alone tells us | What (a,y) tells us |
|---|---|---|
| Same | y | Neither b nor p is determined |
| Different | No fixed y | Both b and p are determined |

The first case holds for 56 of 120 outward heads and 82 of 120 return
heads. We checked all 16 partial assignments of incident edge positions
across all 240 transitions on each side, grouping by the actual assigned
values. The audit independently compared every pair of transitions.
In either case (a,b), (p,b), (p,y) and (a,p) determine the cell. No
other single-edge deduction supplies a new value.

### Minimum simultaneous named values

For each of 252 inputs give the solver the actual pattern of eligible
cells, both outer head seams and the source for free. Ask for the head
at seam floor(w/2) in the last sweep. Allow overwrites, recomputation,
deletion and reverse steps. This measures named edge slots without
coding or control costs. It is an optimistic test of schedules. The
executable solver does not get the pattern.

| Width | Inputs | Pair relaxation | Exact pairs only | Exact pairs plus legal shortcuts | Incompatible rules everywhere |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 1 | 1 | 1 | 1 |
| 3 | 8 | 1 | 1 | 1 | 1 |
| 4 | 16 | 2 | 2 | 2 | 2 |
| 5 | 32 | 2 | 2 | 2 | 2 |
| 6 | 64 | 3 | 3 | 3 | 2 |
| 7 | 128 | 3 | 3 | 3 | 2 |

The old deliberately generous relaxation allowing both a → y and
(a,y) → p everywhere lets a solver walk from a free incoming head in
two slots at any width, inventing the old bit at each step. The table
shows why it cannot be used as a constructive shortcut. The exact
search switches rules independently at each cell.

The search regresses the demanded set through its last useful cell,
retiring every demand the move can supply together and adding its
premises. Failure means closure at that capacity. The audit checked
closure below the reported peak using named edges and the independently
derived implications.

There is also a uniform upper bound d=floor(w/2) in this free-boundary
game. Traverse the left d cells of each row from the free left head,
using the known old bit even when physical motion is reversed. Trade
the first bit slot for the running head. Overwrite each remaining bit
after reading it. At the end release the head and regenerate the first
written bit by walking only column one from the source with the free
left heads, using the released slot. On the last row stop with the
target head. The audit checked that construction on each input.
The previous lower bound for pair moves does not extend automatically
to genuine single-head moves beyond the searched sizes.

## 2 · How to omit a write without keeping the trajectory

The encoder knows the current actual head. The reader starts from the
sweep's starting head and a set of possibilities compatible with the
decoded prefix. For each possibility try both old bits. If all outcomes
write the same bit, omit it. Otherwise store the actual write. Carry
every successor consistent with the chosen write. Distinct input pairs
give distinct successor pairs since the local update is invertible.
Induction keeps the true head in the set. When the set exceeds two,
switch to an uncompressed tail for that sweep. A length index marks
the transition. There is no list of omitted positions.

For reverse access pop the raw tail first, then replay the coded prefix
from its start up to the last required position. Release the symbol if
it was stored. Only then append a symbol to the next stream if necessary.
The two streams can grow from opposite ends of one packed array. After
i positions at most w−i symbols of the old stream and i of the new
stream remain. The code peak is bounded by w. A cold request for the
head after j pairs runs 2j sweeps and dispenses with the final code.

All 2,046 words through width ten matched the full answer. All 8,876
cold requests matched. Forcing the reader to keep just the first
possible successor caused 2,031 rejections for impossible writes.
The other 15 full answers survived. Even though y is predictable,
silently choosing its hidden successor is unsafe.

### All-width falsifier and a broader bound

For an all-ones word the first forward sweep alternates between identity
and the transposition swapping 0 and 1. For either incoming head, the
zero generator gives a head with forward predicate zero. The one
generator gives identity or that transposition, also with predicate
zero. Thus y=b in both states. Both writes are possible at every
position and the reader remains at a singleton after seeing each one.
The first row requires w stored symbols for every w ≥ 2. This applies
even with an unlimited compatible set. Recognizing this particular
word and describing it specially is outside the tested omission rule.

There is a distributional obstruction as well. For a given starting
head the stream is prefix-free at fixed width. Each decision to read
a symbol or infer it follows from the already decoded prefix, including
entry to the raw tail. Thus there are at most 2^(w−d) possible
streams saving at least d bits. At a complete row handoff the pair
(final head, written row) determines the original input, by undoing
every invertible step. For the first sweep the fraction of uniform
inputs saving at least d symbols is at most 120 / 2^d. For any later
fixed sweep it is at most 120² / 2^d, allowing even the starting and
ending heads as free side information. This limits large savings by
this kind of code without assuming independent heads or bits.

More generally, any self-contained lossless handoff for all 2^w inputs
needs at least w configuration bits including metadata. With r later
binary probes allowed, s retained bits must obey s+r ≥ w for the full
answer, as in the [DAG study](DAG_RESULT.md). Unlimited rereads, early
output or deductions across several sweeps change the question. For
example an identity update can emit each bit directly on demand.

## 3 · Full transfer and costs

Eight fresh words and three patterns per width. The first three
numeric columns count writes across all 11 inputs. The exact compatible
set is an offline comparison. It receives no cap, no future bits and
no actual hidden head after the start. The solver gets no offline data.

| w | Forced with actual head | Omitted with exact set | Omitted with cap two | Peak code bits | Peak total bits | Direct bits |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 377 | 140 | 128 | 7–8 | 147–148 | 64 |
| 16 | 1,632 | 318 | 254 | 15–16 | 165–166 | 78 |
| 32 | 6,424 | 707 | 537 | 31–32 | 191–192 | 100 |
| 64 | 25,752 | 1,569 | 1,084 | 63–64 | 233–234 | 138 |
| 128 | 103,694 | 3,280 | 2,175 | 127–128 | 307–308 | 208 |

All 55 full outputs and 55 cold last-head requests passed. Full results
also matched the direct harness baseline, prior cursor and one-row slab.
The tuple-permutation audit reconstructed the answer digests, omission
counts, reverse-read costs and code peaks independently. At width 128,
even on the eight fresh words alone, 75,487 writes were locally forced
but only 2,369 were recoverable by the unlimited prefix rule and 1,567
by the candidate.

Across all 11 width-128 inputs, 103,694 of 180,224 writes (57.54%)
were locally forced. Recoverable omissions fell to 1.82% with the
unlimited prefix rule and 1.21% with the cap. The exact comparison
tested 8,420,180 possible transitions offline. The capped full solver
paid 180,224 real transitions plus 20,862 encoder and 116,224 decoder
trials. Each of the resulting 317,310 transitions uses one group product
and one predicate lookup. It loaded 1,408 source bits, stored 178,049
code symbols, read code symbols 208,918 times and emitted 11 complete
rows and heads. The cold runs needed 317,070 transitions with the same
peak range. Direct uses 180,224 transitions and that many live row reads
and writes. No wall-time gain is inferred.

The packed meter charges the two simultaneous streams by live symbol,
ten indices of bit length max(w,t), twelve seven-bit head registers
including possible states and destinations, and sixteen control bits.
Fixed immutable S5 tables, read-only source, write-only destination
and verification instruments are separate. These are logical space reservations.
Python heap sizes are separate. An uncompressed w-bit row with the same register
reservation has the same worst peak. The earlier methods cost 1,012
bits for the cursor and 512 for the slab at w=128. The matched direct
208 includes control, while its bare harness meter counts 135.

Run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_unary.py`
from the core directory. The two fixed harness trials per width gave
307 bits at width 128. The separate transfer panel reached 308.
PRUNED_NO_SUB_SQRT_SCALING, marginal 1.1562 bits per unit sqrt(T).
**Stop at 3/3.** This closes the conditional row code. It does not
establish a general lower bound for local schedules with single-head
inferences or for multitape simulation.

OFF-FRAME for a complexity crossing.
