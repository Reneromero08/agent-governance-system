# What an observer can forget forever

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B windows.py && python3 -B run.py --verify
Research-Gate: diagnostic closed clock trial and exact finite-state theorem

[Persistent goal and frozen test](GOAL.md) · [Guest](clocks.c) · [Raw boots](boots.json) · [Scores](pairs.json) · [Decision record](../../../../_research/gates/observer-minimum/001.result.json)

**The width of the question determines the memory needed.** Put 128
anonymous hands in 64 slots. Report the number inside a moving window
after each one-slot move. Seeing 32 slots requires at least 138 bits of
state for arbitrary future moves. Seeing 33 requires 171 bits, enough to
specify the entire histogram. Both answers fit in eight bits right now.

## Which memory cost are you looking for?

- **How many states must the observer distinguish?** The derivation below covers the clock. Continue to [boundary changes](BOUNDARY_MINIMUM.md) and [prediction versus recovery](CONCLUSION.md).
- **What can a computation forget if it must restore its input?** Start with [safe forgetting](FORGET.md), then use the receipt tables below.
- **What can a record tell us about an observer?** Compare [who received a signal](JOINT_RESULT.md), [what one trajectory identifies](INTRINSIC_RESULT.md) and [how directions compose](COMPOSE.md).

Each row links the recorded outcome to its design and evidence. Use the
result’s `REPRO` line for the exact command. The [boundary stack trial](STACK.md)
has a different replay from the nested calls study that uses `stack_receipt.json`.

<details>
<summary>What must survive a return or a second visit?</summary>

| Result | Design | Evidence | Replay sources |
| --- | --- | --- | --- |
| [One missing checkpoint bit in QEMU](CLIFF.md) | [Plan](CLIFF_PLAN.md) · [Reread bound](CLIFF_BOUND.md) | [Counts](cliff_summary.json) · [Lean cuts](cliff_audit.json) | [Check](cliff.py) · [Audit](cliff_audit.py) |
| [Repaying a bit before overwrite in QEMU](SETTLE.md) | [Plan](SETTLE_PLAN.md) | [Counts](settle_summary.json) · [Lean cuts](settle_audit.json) | [Check](settle.py) · [Audit](settle_audit.py) |
| [Nested calls and the return schedule](ADAPTIVE_STACK_RESULT.md) | [Plan](ADAPTIVE_STACK.md) | [Receipt](stack_receipt.json) | [Check](stack_check.py) |
| [What survives a single subtree visit](SUBTREE_ONCE_RESULT.md) | [Plan](SUBTREE_ONCE.md) | [Receipt](subtree_once_receipt.json) | [Check](subtree_once_check.py) · [Rigidity](subtree_rigidity.py) |
| [When a partial revisit works](REENTRY_RESULT.md) | [Plan](REENTRY.md) | [Receipt](reentry_receipt.json) | [Check](reentry_check.py) · [Audit](reentry_audit.py) |
| [The cost of recovering a discarded head](REGEN_RESULT.md) | [Plan](REGEN.md) | [Receipt](regen_receipt.json) | [Check](regen_check.py) · [Audit](regen_audit.py) |
| [Predictable writes and unknown heads](UNARY_RESULT.md) | [Plan](UNARY.md) | [Receipt](unary_receipt.json) | [Check](unary_check.py) · [Audit](unary_audit.py) |

</details>

<details>
<summary>Which sweeps and transitions can be skipped?</summary>

| Result | Design | Evidence | Replay sources |
| --- | --- | --- | --- |
| [Skipping sweeps](SWEEP_RESULT.md) | [Plan](SWEEP.md) | [Receipt](sweep_receipt.json) | [Check](sweep_check.py) · [Audit](sweep_audit.py) |
| [Paying to reread a forgotten bit](REREAD_RESULT.md) | [Plan](REREAD.md) | [Receipt](reread_receipt.json) | [Check](reread_check.py) · [Audit](reread_audit.py) |
| [Answering a sweep with one head](BUNDLE_RESULT.md) | [Plan](BUNDLE.md) | [Receipt](bundle_receipt.json) | [Check](bundle_check.py) · [Audit](bundle_audit.py) |
| [Finding the next changed answer](CHANGED_RESULT.md) | [Plan](CHANGED.md) | [Receipt](changed_receipt.json) | [Check](changed_check.py) · [Audit](changed_audit.py) |
| [Computing jumps on demand](DEMAND_RESULT.md) | [Plan](DEMAND.md) | [Receipt](demand_receipt.json) | [Check](demand_check.py) · [Audit](demand_audit.py) |
| [A shortcut for a rare endpoint](ENDPOINT_RESULT.md) | [Plan](ENDPOINT.md) | [Receipt](endpoint_receipt.json) | [Check](endpoint_check.py) · [Audit](endpoint_audit.py) |

</details>

<details>
<summary>Where does the remaining storage cost appear?</summary>

| Result | Design | Evidence | Replay sources |
| --- | --- | --- | --- |
| [Shared gates and frontier space](DAG_RESULT.md) | [Plan](DAG.md) | [Receipt](dag_receipt.json) | [Check](dag_check.py) · [Audit](dag_audit.py) |
| [Peak space across small pieces](PEBBLE_RESULT.md) | [Plan](PEBBLE.md) | [Receipt](pebble_receipt.json) | [Check](pebble_check.py) · [Audit](pebble_audit.py) |
| [Question labels versus schedules](PULL_RESULT.md) | [Plan](PULL.md) | [Receipt](pull_receipt.json) | [Check](pull_check.py) · [Audit](pull_audit.py) |
| [Distinguishing futures on a shared wire](SPLICE_RESULT.md) | [Plan](SPLICE.md) | [Receipt](splice_receipt.json) | [Check](splice_check.py) · [Audit](splice_audit.py) |

</details>

## Derivation

Assume fixed known population N and n positions. After initialization the
observer has no access to the original hands. Use coordinates relative to
the current window. Write h for the histogram, w for the width and C(p)
for the count starting at p, with circular indices. The initial reading
and all future readings are equivalent to knowing one complete turn,
since repeated forward steps visit every position. Then

    C(p) − C(p+1) = h[p] − h[p+w].

Set g = gcd(n,w) and L = n/g. Jumping by w partitions the slots into g
cycles of length L. Equal traces force histogram differences to be constant
on each cycle. Conversely these constants sum to zero because N is fixed,
and every window contains w/g entries from each cycle. All counts agree.

Subtract each cycle's minimum from that cycle. The resulting nonnegative
vector is identical exactly for histories with the same trace. To recover
an answer add (w/g) times the total removed population divided by L to the
window sum on that vector. Moving the observer merely rotates the vector.
This constructs the minimal set of states by the separating suffix argument
in the goal. If g=1, the only possible difference is zero. Full recovery
means histogram recovery. The names of the hands remain invisible.

Each normalized cycle has at least one zero. Its generating series by
population is (1−z^L)/(1−z)^L, subtracting the case where every entry is
positive. Any spare multiple of L can be put back into a cycle without
changing the normalized vector. For fixed N, the number of distinct states is

    [z^N] (1−z^L)^(g−1) / (1−z)^n.

The ceiling of its binary logarithm is the minimum fixed-width state code.
This permits expensive ranking and decoding. It excludes the current input
instruction and transient workspace. [Exhaustive check](windows.py) matches
the count, canonical form and every trace in 378 cases covering 170,163
histograms counted across widths, n=2…10, w=1…n and N=0…6.

## Half-circle implementation

For n=2m, w=m, each cycle is an opposite pair. Retain d[i]=h[i]−h[i+m].
The initial count is (N+sum d)/2. A forward step subtracts d[0] and sends
d to (d[1],…,d[m−1],−d[0]). A backward step inverts that permutation.
A cursor and cached count avoid physically rotating the table. The guest
uses signed 16-bit differences and 32-bit arithmetic. Initialization
reads every input and discards distinctions, so it is not reversible
from the summary alone. No dirty tape is borrowed. Calibration cost is
zero on the exact discrete grid.

| Slots | Hands | Minimum bits at half width | Minimum bits one slot wider | Guest difference array | Direct histogram |
|---:|---:|---:|---:|---:|---:|
| 64 | 128 | 138 | 171 | 64 B | 128 B |
| 1024 | 2048 | 2272 | 2814 | 1024 B | 2048 B |

The array halves storage relative to this histogram layout. The information
bound shrinks by about 19%. The guest does not achieve that bit minimum.
The theorem allows arbitrary future words. For a known short horizon it
can overstate the necessary state. Independent hand motion also breaks the
result. On four slots (0,2) and (1,3) always give one under shared motion.
Advance only the first hand by one and their counts become one and zero.

## Full guest cost

Each cell is median guest TSC ticks per complete job across six boots.
The ratio uses the fastest direct aggregate within each boot. The margin
is the largest absolute deviation of a paired ratio from its median.

| Slots | Moves | Raw scan | Rolling histogram | Prepared counts | Differences | Ratio ± margin |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 16 | 29,737 | 9,243 | 10,044 | 12,599 | 1.348 ± .152 |
| 64 | 512 | 638,434 | 16,000 | 8,836 | 20,155 | 2.264 ± .068 |
| 1024 | 256 | 5,065,116 | 39,297 | 42,572 | 52,633 | 1.338 ± .048 |
| 1024 | 8192 | 161,881,122 | 256,488 | 140,218 | 318,577 | 2.279 ± .029 |

Rolling won every short comparison. Prepared won every long one. Crucially,
the prepared table encodes the **same future distinctions** as the minimal
state, redundantly. A single lookup returns the answer. Differences need
sign handling and accumulation. Both have linear setup and constant work
per movement. Minimal state alone gives no time advantage here.

All 2,586,240 outputs per arm agreed with direct scans. Reversing input
order and complementing the guard caused zero errors. Freezing the initial
count by erasing all updates caused 2,408,010 errors, independently replayed
from the seeds. The compiled stack frames for scan, rolling, prepared and
differences were 28, 20, 24 and 28 bytes, with 176 for the harness.
The combined guest used 8,192 page-rounded read-only bytes and a 97,344-byte
writable segment including stack, input, output and scratch arrays.
The separate 4 KiB guard matched after each arm. Total launch wall time
was 13.824 seconds including generation and checks. See the frozen goal for
timing boundaries. QEMU guest TSC observations include scheduling and
translation overhead. The 48 jobs per boot pool both panel distributions.

Run both REPRO commands here. The replay checks the logs and hashes without
launching a VM. The serial fields are m, moves, four high/low tick pairs
in table order, mismatches, erased-update errors, control errors and changed
guard words. The executable borrows the previous headless launch profile,
entry point and link script. No earlier measurements are reused.

**Decision · STOP_LOCAL_TUNING.** All 24 paired comparisons lost. Keep the
theorem and the direct implementations. For a future mechanism first ask
whether an entire class of input accesses or transitions can be avoided
even by comparison with the best direct summary. Require an explicit
cost separation before another timing campaign.
