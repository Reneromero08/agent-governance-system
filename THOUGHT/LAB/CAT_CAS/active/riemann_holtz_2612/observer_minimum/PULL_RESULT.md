# A seven-bit question label survives. The schedule does not fit.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_observables
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error pull_check.py --verify && python3 -B -W error pull_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** With the coordinate known in advance,
we can evaluate one question at a time from the original input without
forming any intermediate row. The literal recursion needs Θ(w log w)
bits of total workspace at t=w, even allowing a more compact coding of
the same work. The one-row hybrid uses Θ(w). The target is strictly
below w=sqrt(T) by a fixed power. Neither method qualifies.

[Plan frozen at 85436f47e](PULL.md) · [Evaluator](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_pull.py)
· [Checks](pull_check.py) · [Independent audit](pull_audit.py) · [Receipt](pull_receipt.json).
The AGS graph search for observable S5 had no current match. The broader
C-Wall 2 graph lead on [global readouts](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md)
concerns existence with a separate construction cost. We count that cost
here. The [board predecessor](../../../../_refactor/handoffs/KBQA-20261222033521.md)
needed a returning row. This method handles changed rows. Unlike the
[late question](DAG_RESULT.md) and [read-once](CHANGED_RESULT.md) tests,
the coordinate is given before any reads and the source can be revisited.
No hardware dependency or dirty tape.

## 1 · What actually closes under composition?

The head p changes to p a_b at a cell with incoming bit b. Write the
question as f(p h). Its pullback through that cell is f(p (a_b h)).
Prepend the generator while walking backwards. The right factor h
always fits in seven bits. The predicate selector needs four more bits
for the seven binary head coordinates and the two flip predicates.
For a written tape bit at j, keep the old bit b at j and XOR it with
the appropriate predicate on the head just after j. Pull through the
prefix ending at j, then through all earlier sweeps. A head coordinate
starts with a whole sweep. This is exact by substitution at each cell.

All 518,400 combinations of head, generator, factor and predicate
agreed. Reversing the product broke 245,358. The flip predicates each
have 120 distinct translates. The head coordinates have 20 for bit
zero and 60 each for bits one through six. These small orbits describe
a question **given the incoming bits**. The bits themselves are prior
questions. This is where closure of the local algebra stops helping.

### How much information crosses an equal cut?

For each single output coordinate and depth, form a Boolean matrix with
first-half assignments as rows and second-half assignments as columns.
Rank is over GF(2). Distinct rows count the different answers still
possible as functions of the unread half. Entries below are ranges over
all w+7 coordinates at the final depth, with no averaging.

| w | Matrix side | Rank | Distinct rows | Rank of tape bit 0 after two sweeps |
|---:|---:|---:|---:|---:|
| 4 | 4 | 2–4 | 2–4 | 3 |
| 6 | 8 | 6–8 | 7–8 | 7 |
| 8 | 16 | 14–16 | 16 | 15 |
| 10 | 32 | 30–32 | 32 | 31 |
| 12 | 64 | 61–64 | 64 | 64 |
| 14 | 128 | 126–128 | 128 | 127 |
| 16 | 256 | 254–256 | 256 | 250 |

At each tested width from 8 through 16, even a single specified final
bit distinguishes every prefix **as a function of the suffix**. With
one message from the first half, no rereads and no earlier output, each
prefix must give a different message. This costs at least w/2 bits at
these widths. An XOR of k products of separate half-functions has rank
at most k, by summing outer products. Neither observation is a space
lower bound for arbitrary evaluation.

Identity bit zero had rank 1 and two rows. Equality of the two halves
had full rank at every width and needs only a counter, a bit and a flag
when rereading paired positions. Even within S5, tape bit zero at width
16 already had rank 250 at depth two. Two sweep levels need only
O(log w) space by the recursion below. For any fixed depth d, the d
heads crossing the middle determine at most 120^d transcripts. Each
transcript restricts the two halves separately since each side can
replay from those incoming heads. Assign the answer to the side holding
it and restrict that side to answer one. Determinism gives disjoint
rectangles, hence rank at most 120^d. Extrapolating exponential rank
from these small widths at fixed depth would be wrong.

The offline census traversed 87,376 inputs, 20,699,648 cell updates
and 1,302 matrices. At w=16 the raw matrix bits alone occupy
16 × 23 × 65,536 bits before elimination and bookkeeping. The audit
replayed the permutation definitions, eliminated on the transpose and
refined partitions for row counts. No matrix or learned label is
provided to the evaluator.

## 2 · No live row, but an expensive sequence of questions

For each generator needed in reverse, recursively ask for the incoming
bit at that coordinate one sweep earlier. Keep only one running factor
for the head continuation across all earlier sweeps. At depth zero read
the immutable source directly. Emit seven head coordinates and w tape
coordinates sequentially. The answer is never used as scratch.

All 126 words at t=w through width 6 matched the entire oracle answer.
Reversing multiplication broke 123 answers. Omitting the old bit broke
125. Counts per word are independent of its contents.

| w | Reads for one head bit | Reads for full output | Group products | Peak modeled bits |
|---:|---:|---:|---:|---:|
| 1 | 1 | 8 | 16 | 108 |
| 2 | 5 | 44 | 87 | 160 |
| 3 | 32 | 300 | 536 | 212 |
| 4 | 241 | 2,433 | 4,010 | 264 |
| 5 | 2,211 | 23,705 | 36,389 | 316 |
| 6 | 23,597 | 268,532 | 391,285 | 368 |

For source reads, set L(0,j)=1. At depth d, sum L(d−1,i) over the
sweep prefix up to j, plus L(r,i) over all columns for 0 ≤ r < d−1.
A head question uses the full last prefix. For frame counts use zero
at depth zero and add one for every nonbase request. With A nonbase
requests and B reads, the full forest has A+B−(w+7) edges. Each edge
prepends a generator and each nonbase node applies the final factor
to its starting head. Thus products equal 2A+B−(w+7), with A−7 flip
lookups. The audit separately propagated question multiplicities from
the roots down. Both counts match the instrumented small runs.

### Why recoding this schedule cannot get below sqrt(T)

Take just one final head bit. Let m=floor(w/2). For a left-to-right
last sweep keep only requests at the last m positions, or the first m
for a right-to-left last sweep. The prior sweep runs oppositely.
Every retained request includes the entire opposite half in its
required prefix. Alternate halves down to the source. Even discarding
all other branches leaves at least m^t source reads. This applies to
literal expansion without merging, cancellation or skipping requests.

Fix the input and initial dirty bits. A uniform deterministic halting
machine executing that many individual probes cannot revisit an internal
configuration. Include program state, all mutable bits, head positions,
counters and any clock. Write-only output gives no feedback. With S bits
of workspace, finite control and a fixed number of tape heads there are
at most 2^O(S) poly(w,S) configurations. For t=w, the probe count forces
S = Ω(w log w). The explicit stack gives a matching asymptotic upper
bound. An externally supplied unrolled schedule would hide control cost.
This is a bound on executing **this expansion**, even for one bit. A
different way to compute the function need not perform those probes.
Indeed, ordinary forward evaluation already beats that bound.

## 3 · What ran at larger widths?

The literal column below is a recurrence projection, never a large
execution. For actual transfer the hybrid evolves a single in-place
row through w−1 sweeps, then asks all last-sweep questions separately.
This deliberately pays the entire checkpoint. Direct shares the last
sweep across answers and updates the same row in place. The raw harness
baseline was checked too. All three executable paths agreed on all 55
cases including 40 fresh words, and the independent replay matched their
answer digests. The unchanged harness also checked two inputs per width.

| w | Literal reads, projected | Literal bits | Hybrid bits | Direct bits | Hybrid / direct products |
|---:|---:|---:|---:|---:|---:|
| 8 | 51,103,861 | 472 | 116 | 64 | 163 / 64 |
| 16 | 2.776 × 10^18 | 942 | 133 | 78 | 511 / 256 |
| 32 | 2.906 × 10^44 | 1,924 | 158 | 100 | 1,783 / 1,024 |
| 64 | 7.716 × 10^105 | 3,978 | 199 | 138 | 6,631 / 4,096 |
| 128 | 5.550 × 10^247 | 8,272 | 272 | 208 | 25,543 / 16,384 |

For k the bit length of max(w+1,t,8), the packed driver reserves
6k+32 bits including indices, base-case scratch, control and output head.
Each suspended query reserves 3k+40 for depth, position, loop index,
group slots, selector, bits and return control. Literal depth is w.
Hybrid uses one frame and a w-bit row. Direct holds the row with the same
driver and no stack. The harness's bare direct meter counts only w+7.
These are packed algorithmic reservations, separate from Python object
sizes. The fixed common group law, read-only input and write-only w+7
output are external to workspace. Both row methods load w input bits,
then read and write w bits per forward sweep. Each uses w² flip lookups.
Hybrid reads another 7w+w(w+1)/2 checkpoint bits to answer the suffix.
The receipt field reads counts just pullback leaf accesses, so direct
has zero there. No compilation, restoration or setup table is hidden.

From the core directory run
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_pull.py`.
The hybrid received PRUNED_NO_SUB_SQRT_SCALING. Its final marginal
growth was 1.1406 bits per unit sqrt(T). No general multitape simulation
follows. **Stop at 3/3.** A viable alternative would have to combine
many earlier bit questions before expanding them, while avoiding the
full row. A smaller code for one translated predicate cannot do that.

OFF-FRAME for a complexity crossing.
