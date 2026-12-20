# When reads dominate, which clock observer wins?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bandwidth.py --verify && python3 -B bandwidth_audit.py
Research-Gate: diagnostic stopped trial 005 with no advantage over the fastest direct arm

[Read-only starting point](READONLY.md) · [Registered replacement](BURSTS_PLAN.md) · [Guest](bandwidth.c) · [All rates and methods](BANDWIDTH_TABLES.md) · [Accepted boots](burst_boots.json) · [Gate](../../../../_research/gates/observer-minimum/005.result.json)

**The interval beats rolling on local walks under limited bandwidth. A
direct index that retains the initial half and fetches missing bins on
demand wins every such primary comparison.** For sustained sweeps the
one-pass full table wins. All eight primary timing margins failed. Stop
this mechanism. The choice of direct algorithm matters as much as the
input bandwidth.

## The original 95% question

Use 1,024 bins, 2,048 hands and 8,192 random unit moves. These are fresh
panels. Under the strongest pooled limit, the 256-count interval requested
804 source words versus 16,896 for rolling, a 95.24% reduction. The
previous prepared winner already required only 1,534. The new direct
on-demand control needed 658.

| Method | Array bytes | Requests | Pooled ticks | Aligned ticks |
|---|---:|---:|---:|---:|
| Rolling boundaries | 0 | 16,896 | 69,312,569 | 34,996,122 |
| Previous prepared table | 2,048 | 1,534 | 6,396,014 | 6,402,818 |
| One-pass table | 2,048 | 1,023 | 4,296,632 | 4,301,583 |
| Fixed central strip | 512 | 1,551 | 6,516,521 | 4,810,969 |
| On-demand direct table | 3,072 | 658 | 2,786,919 | 2,891,966 |
| Moving interval | 512 | 804 | 3,416,217 | 3,828,018 |

Times are median guest ticks per complete job across six boot means.
Requests are mean logical 16-bit reads. Comparisons below use medians
of paired ratios, so dividing displayed times can differ.

- With pooled credits the interval used 4.93% of rolling time, 53.37%
  of previous prepared time and 79.50% of one-pass time. It took 22.50%
  longer than the fastest direct arm. With aligned lines it took 32.61%
  longer than that arm.
- At the same 512-byte array allocation, the interval used 51.77% of
  the fixed strip's time with pooled credits and 80.30% with aligned
  lines. Its kernel frame was eight bytes larger. This comparison does
  not establish an optimum at equal total workspace.
- With the limiter off, the one-pass table won the large random case.
  The pooled interval took 1.81 times its time. With increasing limits
  of 256, 1,024 and 4,096 ticks per word, that ratio became 1.23, 0.875
  and 0.795. The on-demand control had already overtaken both by 256.
  The off mode still executes the common port bookkeeping. Comparing
  to the previous ordinary-RAM test would mix instrumentation and pacing.
- During a sweep the interval misses every step. It took about 16 times
  the one-pass table's time under either tight limit.

## Why direct reuse matters

All methods receive an immutable histogram. They ingest the first m
bins for the initial count. For p in the first half, knowing h[p] and
h[p+m] gives the step difference. The opposite count follows from
C(p+m)=4m−C(p). The previous prepared method rereads the first half.
The one-pass version stores that half in the output lookup array during
ingestion, then overwrites each used bin with its answer. Preparing m
distinct positions needs m−1 steps, hence 2m−1 source reads in total.

The lazy method keeps those first m bins and a 2m-entry answer array.
If the next position is new, the current answer and one already stored
endpoint leave only one new bin to fetch. Fill both opposite answers.
Thus requests equal m plus the number of distinct positions modulo m
visited after excluding the initial residue. The moving interval retains
answers alone, paying two source reads on a miss and potentially repeating
a miss after eviction. Its advantage here is smaller clean storage.

## Primary comparison

Each entry is interval time divided by best direct time. The margin is
the largest absolute deviation from the median across six matched boots.
A ratio plus margin no higher than 0.95 was required in every cell.

| Slots | Motion | Pooled | Aligned | Winner in all six boots per transport |
|---:|---|---:|---:|---|
| 256 | Random | 1.357 ± 0.045 | 1.652 ± 0.054 | On demand |
| 256 | Sweep | 16.098 ± 0.047 | 16.074 ± 0.036 | One pass |
| 1,024 | Random | 1.225 ± 0.010 | 1.326 ± 0.045 | On demand |
| 1,024 | Sweep | 16.122 ± 0.037 | 16.123 ± 0.020 | One pass |

## What QEMU measured

A source port in the freestanding guest controls throughput. At rate r
a grant of 16 words costs at least 16r TSC ticks from job start or the
last grant. No accumulation beyond one pending grant. Computation can
overlap the interval until the next grant. Pooled mode permits any 16
addresses per grant, including a charged partial final grant. Aligned
mode fetches 16 consecutive words on each miss and retains the two most
recent lines. A hit needs no grant. Both start empty each job. Commands
and clean arrays use ordinary guest memory. Rates are cost per word,
so a larger number means a tighter limit. These are guest-enforced
source models, not measurements of a physical bus or QEMU host RAM limits.

All six arms use the same port code. With the limiter disabled all enforced
wait counters were zero. At r=4096, even the lowest interval wait fraction
among the 48 primary aggregates exceeded 88.6%. No timed job undershot
its grant floor. For the large random walk, pooled interval reads occupied
811 granted words on average. Line fills moved 913. Rolling benefited from
spatial reuse, dropping to 8,598 transferred words in aligned mode.

Both setup and output stores are timed. The shared port includes 64 bytes
of line storage plus tags and timing counters. Its state is included in the
1,536-byte guest harness frame. The shared get and renew frames are 40 and
32 bytes. See [individual frame and array costs](BANDWIDTH_TABLES.md).
The combined executable uses 16,384 page-rounded read-only bytes and
78,976 writable bytes including reserved stack and fixtures. No calibration
on the exact grid. No dirty bits borrowed. Input, commands and the separate
4 KiB guard were checked after every job. Total launch time was 14.34 seconds
including untimed generation, audits and controls.

## Failure record and verification

The [first protocol](BANDWIDTH_PLAN.md) produced an invalid fixed-strip
control. I reversed the subtraction for backward growth. All six original
boots were rejected. [Stop record](../../../../_research/gates/observer-minimum/004.stop.json)
and [excluded logs](bandwidth_boots.json) are retained. Revision 571cb6135
pins the failed code. The replacement protocol was frozen at d52ec5191
before new runs. It adds aligned line transfers alongside pooled credits.
The corrected guest first tests every single occupied slot on 32- and
64-slot clocks with forward and backward motion, all arms and both ports.
It exits on a mismatch before measurement.

Six accepted fresh boots, seeds 7811–7816, matched all 47,195,136 timed
outputs and 11,798,784 half-turn control outputs. The guest checks every
element. Host replay independently regenerates stream checksums from
rolling counts and prefix sums, reconstructs traffic using address traces
and recency queues, and verifies the [scores](bandwidth_pairs.json) and
[costs](bandwidth_costs.json). Use both REPRO commands here. Serial rows
identify m, sweep flag, line flag and rate. Each method in table order
reports elapsed high/low words, wait high/low words, reads and grants.
The final five values are the oracle checksum and aggregate counts of
answer errors, control errors, changed words and timing violations.
