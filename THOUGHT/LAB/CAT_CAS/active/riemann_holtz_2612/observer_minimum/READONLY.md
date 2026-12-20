# What changes when the input stays readable?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B readonly.py --verify && python3 -B readonly_audit.py
Research-Gate: diagnostic closed trial 003 with all sixteen timing margins missed

[Goal](GOAL.md) · [Frozen comparison](READONLY_PLAN.md) · [Guest](readonly.c) · [All 112 measurements by method and regime](READONLY_TABLES.md) · [Boot records](readonly_boots.json) · [Scores](readonly_pairs.json) · [Gate](../../../../_research/gates/observer-minimum/003.result.json)

**Keep the original input.** The [84-bit residual](CONCLUSION.md) only applies
if an anonymous 64-bin histogram must be recovered from the predictive code
and a separate field, with no other copy. Here the original is always
available. No source recovery operation or residual is needed. The task
requires the borrowed tape to finish unchanged. No algorithm needed to use
it at all. These tests therefore give direct baselines for catalysis.

## Decision from six QEMU boots

- **Supplied histogram, small clean workspace.** Keep the cursor and current
  count. Read the two bins crossing the boundary per move. This uses no
  auxiliary array. The compiler reported a 32-byte kernel frame.
- **Raw hand list.** A scan can run without an auxiliary array but pays per
  hand each time. With space for a histogram, build it once. Setup, including
  zeroing and ingestion, is timed. Rolling with this index won 23 of 24
  short list comparisons.
- **Long walks, either source.** Prepare every possible answer. This won
  all 48 long comparisons, including setup and output. The table takes
  128 bytes on 64 slots and 2,048 bytes on 1,024 slots. The half-table
  trades an extra complement check for half the table space.
- **Bounded reuse.** The larger moving cache lost all 96 boot/stratum
  comparisons to the best direct control. The eight-slot cache also
  never won. All 16 registered timing margins failed. Stop here.

### Example: 1,024 slots, 2,048 hands, 8,192 random moves

| Source | Method | Array bytes | Frame bytes | Source reads | Guest ticks |
|---|---|---:|---:|---:|---:|
| Histogram | Rolling | 0 | 32 | 16,896 | 304,997 |
| Histogram | 8 cached counts | 16 | 48 | 2,578 | 345,546 |
| Histogram | 256 cached counts | 512 | 60 | 792 | 311,967 |
| Histogram | Half table | 1,024 | 32 | 1,534 | 186,782 |
| Histogram | Full table | 2,048 | 40 | 1,534 | 127,696 |
| Hand list | Rescan | 0 | 36 | 16,779,264 | 154,662,690 |
| Hand list | 256 cached counts | 512 | 64 | 288,313 | 3,068,601 |
| Hand list | Half table | 1,024 | 32 | 2,048 | 219,577 |
| Hand list | Build histogram and roll | 2,048 | 28 | 2,048 | 256,106 |
| Hand list | Full table | 2,048 | 28 | 2,048 | 150,291 |

Source reads are mean logical 16-bit values per job. Ticks are medians
of six per-boot means across 12 panels each. Ratios in the registered
scores are medians of within-boot ratios to the fastest matched control.
Those differ from dividing the table's medians.

On the histogram, the 256-entry interval hit 98.29% of moves. It reduced
total source reads by 95.32% versus rolling but took 2.29% more median
ticks. It took 2.44 times the full-table time. On a sustained sweep, every
move missed. Even with the same number of source reads as rolling, the
cache cost 639,329 versus 302,922 ticks. Bookkeeping matters.

A way to price the tradeoff is to append a hypothetical surcharge per
source value, leaving everything else fixed. In the example, the large
cache breaks even with rolling at about 0.43 extra ticks per read and
with the full table at about 248.2. These are arithmetic break-even points
from this table. No delay was injected. Actual memory latency, contention
and transfer granularity need separate evidence.

## Minimum retained information with rereads

Let the ring have 2m slots and N=4m hands. C(p) counts the hands in
[p,p+m) modulo 2m. For arbitrary future unit movements and no replay of
past commands, the cursor alone suffices when one can recompute C(p)
from the input. In the worst case all 2m cursor positions must be
distinguished. Fix every hand at slot zero. The resulting half-circle
indicator has least period 2m. For any two different positions some
common number of forward steps gives different outputs, even with the
very same source available. Thus the exact persistent minimum is 6 bits
for 64 positions or 10 for 1,024. This counts state between commands,
excluding output, transient counters and any externally supplied cursor
or clock. If the caller supplies the absolute start each time, even this
cursor can be omitted.

For the rolling method, retain an additional count in 0…N (8 or 12 bits).
For d=±1 let e=p when moving forward and p−1 otherwise. Then

    C(p+d) = C(p) + d · (h[e+m] − h[e]).

Indices wrap. Only two source values are needed with indexed input.
With just C(p), p and known N, these two probes are worst-case necessary
for m≥2. Take both half totals positive. Whichever single slot is probed,
vary the boundary bin of the other half by transferring a hand inside
that half. The previous count and probe stay fixed, but the answer changes.
Keeping another cached distinction changes the premise.

For the raw list, a fresh exact count needs every position in the worst
case. An uninspected hand can lie on either side. Even with the previous
total known, an uninspected hand may occupy the departing slot or another
slot in the same half. The indexed and raw models are different. The
1,024-slot indexed fixture uses 2,048 source bytes and the raw fixture
uses 4,096. At 64 slots these are 128 and 256 bytes. Direct indexing
assumes 16-bit bins, not the theoretical 171-bit jointly ranked histogram.
No input expansion is given free to the raw algorithms.

## Algorithms and accounting

In the [tables](READONLY_TABLES.md), h means supplied histogram and l
means raw hand list. All methods emit the initial count and every subsequent
answer without consulting future moves.

| Suffix | Work | Histogram source reads | List source reads |
|---|---|---:|---:|
| scan | Recompute each output | m(T+1) | N(T+1) |
| roll | Two boundary accesses per move, index list first | m+2T | N |
| full | Prepare all starts using complementary counts | 3m−2 | N |
| half | Prepare m answers and recover others by N−C | 3m−2 | N |
| last_edge / ldiff | Remember last boundary change / build signed differences | m+2E | N |
| 8 or wide | Moving interval with K=8 or m/2 answers | m+2F | N(1+F) |

T is move count. E counts boundary changes including the first edge, F
counts cache misses. The cache tracks an unwrapped interval. A miss extends
one end by one step and evicts the other end only when full. Consecutive
positions have distinct indices modulo K inside that interval. The cache
starts with only position zero valid. No clearing or per-entry tags are
needed. The host replay instead maintains least-recently-used positions.
On a unit walk the last K distinct visited positions form the same interval.
A sweep revisiting a physical position after a turn has already evicted it.
Counts and signed differences fit 16 bits throughout. The grid is exact,
so no calibration or floating conversions are involved.

Source reads exclude instruction fetches, accesses to derived arrays, the
T bytes of movement input and 2(T+1) bytes of answer stores. They describe
the algorithm, not bus transactions. All these costs execute inside timing,
including cache control and miss counters. A miss counter can add overhead.
The 112-row table lists active array slots and compiler stack frame bytes,
not a claim of total machine space. Registers, code and the harness are
separate. The combined guest reserves arrays at maximum size and shares
them across methods. Its page-rounded read-only segment was 16,384 bytes
(cap 61,568), writable segment 87,168 bytes including a 16 KiB stack,
and harness frame 448 bytes. Each job receives only its own const source,
moves and output pointer. The harness keeps independent copies for audits.
These are logical read-only inputs checked after each job, without page
protection. The 4 KiB dirty guard is separate.

## Verification and limits

The [precommitment](READONLY_PLAN.md) is at b90ddbebb. Six reduced-priority
headless boots used the existing Lab profile. Launch wall time totaled
31.08 seconds including setup and checks. All 18,103,680 timed answers
across seven methods and as many complemented-guard answers matched a
circular prefix oracle. Guard, sources and movement inputs matched after
each job. Holding the first answer fixed would have missed 2,468,170
of 2,586,240 answers counting both input formats. No restoration was
needed inside the timed kernels. Harness initialization, oracle, input
and tape checks are outside timing.

The first 64-slot short random row for each format includes cold guest
execution. Its histogram winner varied across boots. Do not infer a
minimum useful horizon from these two sampled lengths or assume the
cold-start difference is purely a property of the walk. The other strata
retain their prescribed order. The experiment measures QEMU guest TSC,
not host hardware cycles. No result here establishes a catalytic advantage.

Run the two REPRO commands in this directory. The first verifies the source
digests, raw lines, all rolling stream checksums, cache misses, scores and
[costs](readonly_costs.json). The second regenerates every stream signature
with a separate prefix computation and checks the medians, margins,
winner counts and table. The raw lines contain m, T, sweep and list flags,
seven triples of high ticks, low ticks and misses in table order, followed
by the oracle checksum, frozen-count errors, control errors, output errors
and altered words. The last four counts are shared by both formats for
the same panels. Guest correctness uses exact elementwise checks. The
host regenerates signatures rather than capturing each output separately.
