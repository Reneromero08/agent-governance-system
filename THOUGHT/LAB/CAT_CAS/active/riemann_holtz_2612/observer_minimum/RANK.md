# How much does it cost to use the 256-byte prediction code?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B rank_guest.py --verify && python3 -B rank_audit.py
Research-Gate: diagnostic closed comparison of finite-horizon codes and on-demand boundary updates

[Minimum information](BOUNDARY_MINIMUM.md) · [Frozen design](RANK_PLAN.md) · [All timings](RANK_TABLES.md) · [Raw serial](rank_boots.json) · [Decision](../../../../_research/gates/observer-minimum/007.result.json)

**Neither codec beat ordinary four-bit boundary updates in any of 96
bandwidth-limited pairs.** This includes repeated walks with expensive
overflows. Both codes made zero source probes after construction.
Their ability to predict every possible movement cost more than learning
the changes actually encountered. The unpaced controls also lost all 96
pairs. No dirty memory was used.

## Total QEMU time divided by ordinary packed time

Lower is better. Each number is the median of six within-boot ratios,
including setup and all online work. Each pair has the same clean limit.
The literal rank and streaming runs use different workspace limits.

| 220-step jobs per histogram | Stream, pooled | Stream, aligned | Literal rank, pooled | Literal rank, aligned |
|---|---:|---:|---:|---:|
| One random walk | 3.65 | 27.55 | 47.41 | 46.44 |
| One sweep | 2.66 | 20.58 | 35.28 | 35.47 |
| 16 random walks | 7.44 | 27.96 | 43.15 | 41.79 |
| 16 walks with concentrated mass | 5.07 | 9.47 | 6.74 | 7.89 |

The registered test used the faster of ordinary packed and another
control under each cap. All 16 strata missed the required 5% saving
after maximum deviation from the median. The [tables](RANK_TABLES.md)
include setup, remaining time, traffic and the paired margins for both
rates. [Per-boot ratios](rank_costs.json) retain both comparisons.

## Where the time went

On one pooled random walk the ordinary packed method averaged 533.4
source words, including 512 for the starting count. It took 2.24 million
guest ticks. The streaming implementation used 1,832 words and 8.23
million ticks. Its setup alone took 7.55 million. The literal rank read
952 words. It took 90.00 million ticks to construct and clear temporary
state and another 16.95 million to decode and answer. Phase medians
are independent.

In the pooled heavy batch the streaming method cut reads from 4,470.4
to 1,832 versus four-bit packing. Repeated decoder restarts cost it
82.39 million ticks after setup. Total time was 89.96 million versus
18.35 million. A stronger direct control fit eight-bit values at the
central 72 edges and four-bit values at the remaining 368. It used
586.1 words and 2.58 million ticks. This control was allowed the same
220-step horizon. Its wider center happens to cover the concentrated
mass in this stress case. That placement is not guaranteed generally.

Even free decoding would leave the measured streaming setup slower than
the better direct method on every primary cell by median time. The same
holds for the literal rank. Stop local tuning. The information minimum
remains useful as a storage guarantee. A future speed claim would need to
change what must be acquired or when, with the same access for the baseline.

## What each comparison pays for

| Matched methods | Data | Temporary | Stack | Port | Registers | Total |
|---|---:|---:|---:|---:|---:|---:|
| Packed, mixed width, streaming subsets | 256 | 0 | 224 | 112 | 32 | 624 B |
| Packed, full width, literal rank | 256 | 3,328 | 512 | 112 | 32 | 4,240 B |

[Guest](rank_guest.c) · [Stack switch](rank_stack.S) · [Streaming codec](rank_stream.h) · [Literal rank](rank_exact.h)

The literal implementation uses a 256-byte field and temporary big
integers, boundaries and subset indices. It computes the original Python
ordinal for 440 changes in order 0,511,1,510,…,219,292. Before decoding
it zeroes all temporary bytes using volatile stores. It decodes once and
uses the resulting table for the entire job. The full-width control uses
the additional room to avoid overflows on demand. We have no literal-rank
timing at 624 bytes. The small-cap codec uses a different serialization
of the same three subsets and the same known starting count.

Both ordinary packed arms implement the [previous rule](EQUAL.md)
with the new reset and horizon interface. They replace a cached first
bin with its signed difference at first contact. Overflow requires exact
source reads. All methods share a stack switch and pay for clearing their
entire allocation, port setup, construction, movement, resets, source
waits, decoding, and every output store. No external calibration. The
setup timestamp splits the total just after direct ingestion or encoding.
A sealed port rejects subsequent codec reads. The guest checks a 32-bit
timestamp span per call and accumulates in 64 bits.

The stack bounds including 16 bytes for entry are 188 and at most 352
bytes. Guards cover every allocation and the disabled temporary and stack
regions. All eight general registers are charged. The combined executable
uses 24,576 page-rounded read-only bytes and 52,416 writable bytes including
harness, source, commands, output, guard regions and reserved stacks.
The harness uses a separate stack. Fixtures, prefix-sum oracle, checksums,
verification, serial output and boot are outside timing. Output is never
used as scratch. Allocation checks use compiler reports and canaries.

## Why streaming fits the original cap

For q negative changes, the three subsets have combined cardinality

    P = C(440,q) C(A,q) C(2048−A+440−q,440−q).

Write q in nine bits. Interleave sign memberships, cumulative loss
endpoints and gain separators in the other 2,039 bits. At each binary
decision the ideal hit probability is remaining hits divided by remaining
positions in that subset. Sampling without replacement gives each legal
combined choice probability 1/P. The first pass computes A and q in
952 reads, the second reads 880 endpoints in distance order. This order
alternates the two sides and displaces both aligned port lines repeatedly.
The aligned model charges 940 fills for this implementation. A decoder
advances sequentially, caches the last change and restarts for an earlier
coordinate. Neither the order nor the restart cost is intrinsic to all codes.

The [replay](rank_guest.py) checks the precision bound with integers.
For fixed q the ratio P(A)/P(A−1) crosses one at
q(2048+441−q)/440. Checking the clipped floor for each q gives the
maximum at q=197, A=1026. The 31-bit arithmetic interval renormalizes
above width 2^29. Rounding a split loses less than one integer unit
and each possible branch has probability at least 1/2488. Across at
most 2,928 decisions the final unscaled width is at least

    (1 − 2928 × 2488 / 2^29) / max(P) > 2^−2039.

Thus at most 2,038 renormalizations occur, including deferred middle
steps. The normalized interval straddles one half. Choosing that midpoint
emits a one, zeros for deferred steps and zero padding. The final code
fits. This proof covers arbitrary populations at the specified scale.

## Checks and limits

Six reduced-priority headless QEMU boots, seeds 9311–9316, took 13.45 s
including checks. Each cell aggregates two panels per boot. Inputs are
paired across methods, pacing and port policies. The clocks have 1,024
slots and 2,048 hands. Each walk restarts at zero. The stress panels put
1,024 hands in groups of 64 near the origin with alternating sides.
Preflight covers both sweeps, single-bin extremes, the largest subset
block and an all-negative vector. All 2,164,032 timed outputs and 1,082,016
half-turn control outputs agreed. Input, commands, allocation guards and
the separate 4 KiB dirty guard were intact.

The host regenerates commands and histograms, checks fingerprints of
both full codes and output traces, and replays every probe and grant
total. [Second check](rank_audit.py) shares fixtures, independently
recomputes counts by prefix sums, decodes the host streaming bytes, and
reconstructs the timing tables from raw serial. Fingerprints are 32-bit
checks, not bytewise comparisons. Rates are a modeled source bottleneck
inside QEMU. No claim about a physical bus, optimal codec or catalytic
speedup follows.
