# Local jumps on demand, with no global transition map

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: demand_jumps
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error demand_check.py --verify && python3 -B -W error demand_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** Exact demand generation worked through
width 128. A local jump computes both the outgoing head and all changed
bits in a block. The solver constructs each requested entry once per
input and restores an arbitrary borrowed bit. It still visits every
sweep. Direct evaluation shares the local jumps and avoids the cost of
determining which route was taken. There is no catalytic space gain.

[Frozen plan](DEMAND.md) at b414a94f3 · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_demand.py)
· [Checks](demand_check.py) · [Scalar audit](demand_audit.py) · [Receipt](demand_receipt.json).
The AGS graph led to the [previous board card](../../../../_refactor/handoffs/KBQA-20261222030531.md)
and [global consistency work](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
We used the [earlier jump construction](CHANGED_RESULT.md), the
[two-sweep boundary test](ENDPOINT_RESULT.md) and the immutable law
directly. No cross-query table or endpoint advice enters the solver.

## 1 · Why the obvious demand compiler replays the history

P is one left and right round trip on a head and tape. For n=w/2 request
P^a and P^b in both orders, a=floor(n/3), b=n−a. Split missing powers
recursively into two halves and retain exact (state, duration) results
during one query. Grant the order and restoration for free in this
diagnostic. Verify the complete output digests against the previous study.

| w | Seeded orders | Generated nodes | Single-trip leaves | Trips saved |
|---:|---:|---:|---:|---:|
| 6 | 128 | 512 | 384 | 0 |
| 8 | 512 | 3,072 | 2,048 | 0 |
| 10 | 2,048 | 16,384 | 10,240 | 0 |
| 12 | 8,192 | 81,920 | 49,152 | 0 |

The first n states on every tested orbit were distinct. Two nodes with
the same starting state would have to start at the same time. Intervals
beginning together are either identical or nested with unequal duration.
Hence there is no second use of a key. Each query makes n base calls
and stores 2n−2 results across the two binary trees. Each record needs
the starting and ending states, each w+7 packed bits, and a duration,
before indexing and recursion overhead. A two-state alternating control
needed just two base calls for a 4+8 request. This proof concerns
composition by subdivision. It leaves algebraic shortcuts open.

More generally, black-box access alone cannot guarantee fewer than n
queries to compute P^n(x) on an arbitrary permutation of at least 4n+2
states, even with inverse queries. Fix any dirty seed. For a previously
unconstrained edge, answer with a fresh vertex in the requested direction,
keeping exposed components as paths. Include x as initially seen. After
fewer than n calls the forward path from x is too short. Complete it
with fresh vertices up to step n in two ways with different last vertices,
then close all paths into cycles. Both permutations agree with the
transcript. This argument does not impose a black-box restriction on
the actual S5 solver. Its known local law is precisely what we use next.

## 2 · Recover the route from the source instead of a label table

For even t≥6 take n=t/2. Change the split to 1 and n−1. The old split
was tested in round 1. The new split makes one proposed middle state
checkable without recomputing a long power. Seed zero selects P first.
Seed one selects P^(n−1) first. Both orders give P^n.

To check whether middle state (q,y) is exactly P(e,x), start with
heads l=e and r=q. At column i run the left step on x[i] to obtain
a new l and intermediate bit v. Reject if v XOR nlR(r) differs from
y[i]. Otherwise undo the right multiplication via r ← r gR[v]⁻¹.
After all columns accept exactly when l=r. The right update is uniquely
invertible given v. Column agreement plus the turn equality is therefore
necessary and sufficient. No table of reachable states is needed.

Before overwriting a one seed, test for a collision. If the long route
also reached P(e,x), leave the seed intact and take the remaining one
trip. Otherwise move the low tape bit to the borrowed position, clear
its original slot and discard the route. Test the middle state using
that borrowed bit. Acceptance means seed zero. Put the bit back, restore
the seed and complete the other span. The decoder reads only the source,
middle state and immutable group law. The block cache is never consulted
to infer the seed. The reserved tape slot remains charged. Splitting
the two time spans does not avoid simulating their sweeps.

**Control correction.** The plan incorrectly predicted a collision at
six sweeps on the two previous witnesses. They obey P²(s)=s and
P(s)≠s. Six sweeps compare P with P², so both are near misses. We kept
those runs and added eight sweeps in the same round to compare P with
P³. Both widths 14 and 124 exercised the escape as predicted by this
correction. No solver or thresholds were changed for it.

All 10,880 seeded computations at widths 6, 8, 10 and 12 returned
the full oracle answer and restored the bit. There were no escapes
on those inputs. Reversing route decoding broke every answer. Omitting
repair kept answers correct but damaged 5,520 banks. Corrupting the
low output bit on cache hits broke all 5,087 direct cases with hits.
The scalar audit independently reconstructed the complete orbit states,
cache keys and route-check lengths from permutations.

## 3 · Generate only needed block actions

Use k=max(2,ceil(log2(w)/2)). Pack k adjacent cells, with the lowest
index in the low bit. Key a jump by sweep direction, incoming head and
block word. Reverse sweeps consume the same representation from the
high end. On a miss execute exactly k cell transitions and store the
new head and word. A hit returns both at once. The short final block
always uses scalar steps, including when visited first. The head and
block determine all k updates independently of surrounding cells.
Induction over visits therefore proves the equivalence to replay.

A fresh direct-address array reserves 240·2^k slots. Zero denotes
unbuilt and every packed result is stored plus one. Only requested
entries are generated, but all slots are initialized and charged.
No array is indexed by the full w-bit tape. With B=t floor(w/k)
requests, D distinct keys, and U=t(w mod k) scalar tail steps, the
generator executes exactly kD+U cell steps. The B−D hits skip k
steps each. A second implementation eagerly shares prefixes across
local words at a cold cost of 480(2^k−1)+U steps. We price this comparator
by the recurrence plus measured tail steps. The replay builds the
reference table and checks the contents of every miss. Its table is unavailable to the
candidate. Matched direct uses the same lazy generator with no bank.

### Eight fresh words per width

Totals are per eight words for a single seed. Each ordinary cell
uses one group product and one nonlinear predicate. The adaptive
columns include fold verification and show predicates. For seed zero
products are identical. Seed one used 16 fewer products than predicates
per row because its two checks per word stopped on a mismatch.

| w | k | Requests | Distinct keys summed | Raw | Matched lazy | Adaptive 0 | Adaptive 1 | Eager direct |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 256 | 242 | 512 | 484 | 612 | 576 | 11,520 |
| 16 | 2 | 1,024 | 932 | 2,048 | 1,864 | 2,120 | 1,904 | 11,520 |
| 32 | 3 | 2,560 | 2,308 | 8,192 | 7,436 | 7,948 | 7,504 | 27,392 |
| 64 | 3 | 10,752 | 7,684 | 32,768 | 23,564 | 24,588 | 23,648 | 27,392 |
| 128 | 4 | 32,768 | 20,190 | 131,072 | 80,760 | 82,808 | 80,808 | 57,600 |

All 40 fresh and 15 structured inputs passed with both seeds, including
the largest width without global tables or a size fallback. Products and
predicates both fell below raw on 25/40 fresh inputs for seed zero and
32/40 for seed one. Across all 40, matched lazy used 114,108 of each.
Seed zero used 118,076 of each. Seed one used 114,360 products and
114,440 predicates. Previous run powering on these same words required
134,485 products and 154,895 predicates. These counts exclude host timing.

At width 128 the mean was 2,523.75 generated entries out of 3,840.
A full **local** builder used fewer cell steps because each prefix
was extended once. This does not vindicate the previous exponential
full-state compiler. Neither matched method pays the route tests.

### Storage and other costs

- The candidate packs w source bits and emits w+7 output bits. Count
  another w+7 bits if a separate sink is required. Common group tables
  are read-only. Each fold sets up two fixed inverse indices and reads
  one source and one proposed bit per checked column. Across 40 fresh
  inputs the solver read 1,984 initial source bits plus 1,984 extra
  for seed zero or 166 for seed one. The bank has two selector reads,
  two data reads and two writes on a normal call. An escape leaves
  it untouched after selection.
- Per query, pay slot initialization, B key calculations and lookups,
  D inserts, B packed cell-block loads and stores plus tail visits.
  The eager comparator builds a level at a time, retaining the previous
  level and filled direction while constructing the next. Its temporary
  storage is additional to the completed local table. Ordinary replay
  uses wt single-cell loads and stores. Audits and reference traces
  are outside solver state.
- The candidate charges 16 bits per slot at tested sizes, w live tape
  bits, 16 counters of bit_length(max(w,t,slots)), six seven-bit head
  registers, 24 scalar bits and one borrowed bit. At 128 this is
  **61,826 clean + 1 dirty** including 61,440 clean cache bits.
  Matched direct fits the same clean budget without the bank. Raw
  takes 198 clean under the earlier accounting, or 135 under the
  harness's minimal meter. These are packed budgets, excluding Python
  object overhead. The wrapper's seed check is outside the algorithm.

In a word RAM with logarithmic word size and constant-time indexing,
the construction needs O(wt/k + k·2^k + tk + w) word operations
including packing and tests. An appropriately sized slot uses O(k+1)
bits. For balanced w=t this gives O(T/log w) word operations and
w + O(sqrt(w) log w) clean bits. The direct method shares the same
bound. This uses packed random access and is no multitape time claim.
The full live tape alone still costs sqrt(T).

The [immutable harness](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
pruned at a marginal 481.25 modeled bits per unit of sqrt(T) on the
last interval, which includes a block-size step. From its directory
run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_demand.py`.
The receipt pins the earlier digests and source files.

**Stop.** The method removes global precomputation. It cannot reduce
the number of whole sweeps on ordinary inputs, and direct inherits
the same local reuse. The remaining question is what property of the
visible law could generate a long-time jump without visiting the orbit
or keeping a complete row. No general separation is established.

OFF-FRAME for a complexity crossing.
