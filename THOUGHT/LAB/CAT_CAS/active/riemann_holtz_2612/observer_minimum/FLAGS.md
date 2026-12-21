# Fixed order still fits at 7,800 / 5,000

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B flags.py --verify && python3 -B flags_bound.py && python3 -B flags_audit.py
Research-Gate: diagnostic trial 025 · stop local tuning

[Previous result](TIGHT.md) · [Frozen plan](FLAGS_PLAN.md) · [All costs](FLAGS_TABLES.md) · [Raw captures](flags_boots.json)

**Yes, after changing the shared arithmetic.** With the previous code,
only compiled rotation cleared both limits. Its fixed counterpart missed
by 144 instructions. Computing the common cost once now lets even the
small fixed loop qualify. The strongest fixed schedule for interval
headroom has 1,032 instructions left on advances and 908 on replies.

| 64 sites in QEMU | Peak interval | Peak reply | Both pass | Total ticks per stream | With inverse |
|---|---:|---:|---|---:|---:|
| Previous loop fixed | 8,609 | 4,092 | No | 126,211 | 145,751 |
| Previous loop rotating | 8,210 | 4,230 | No | 124,459 | 145,504 |
| Previous compiled fixed | 7,944 | 4,092 | No | 128,916 | 148,256 |
| Previous compiled rotating | 7,608 | 4,230 | Yes | 130,922 | 151,699 |
| New loop fixed | 7,433 | 4,092 | Yes | 113,529 | 134,052 |
| New loop rotating | 7,034 | 4,230 | Yes | 112,852 | 134,763 |
| New compiled fixed | 6,768 | 4,092 | Yes | 119,005 | 138,860 |
| New compiled rotating | 6,432 | 4,230 | Yes | 123,890 | 145,224 |

Peaks are guest instructions over every stream, including stress and
changed futures. Elapsed totals take an equal mix of sparse, dense,
burst and boundary streams, averaging both orders before taking the
median across seeds. The [ledger](FLAGS_TABLES.md) includes stress
timing separately. All eight rows are from the same fresh experiment.

## Where rotation matters

For this budget I would use **the new fixed loop**. It has the lowest
median total including inverse recovery among qualifying schedules.
In paired medians the rotating loop took 0.2% less time before inverse
and 0.7% more with inverse. The compiled rotating schedule took 3.3%
more before inverse. These ratios use matched seeds, so they can differ
from dividing table medians. The fixed loop itself saved 9.8% against
its old arithmetic before inverse and 7.8% including it.

Rotation buys advance headroom. With compiled schedules it saves 336
instructions on the longest interval and costs 138 on the longest
reply. At a 5,000 reply cap, **6,432 through 6,767** is the interval
range where only rotation qualifies among these eight methods.
That range follows from the worst paths below. It makes no claim
about any untested direct algorithm.

## Why the arithmetic works

Each word is `4m + f`. Here m is the smaller cost in half units above
a shared origin. Flag 0 means a tie, 1 favors the first polarity and
2 favors the second. The two outputs share the same sum of minima.
Only the second preference changes between them.

    f = x & 3
    g = y & 3
    base = x + y - f - g
    left  = base + lift(f | g)
    right = base + lift(f | flip(g))

| Argument | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| flip | 0 | 2 | 1 | unused |
| lift | 0 | 1 | 2 | 4 |

Opposite preferences give union 3. Lifting it to 4 increments the
minimum and clears the preference. For flip, multiply by 0xa000,
keep the low 16 bits and shift right 14. For lift use 0x2c00 and
shift right 13. These are exact integer maps on the indicated domains.
The [generator](flags_lanes.py) compares both results to the old pair
on all nine flag pairs and all multiples of four through 65,528.
The [range argument](DUAL.md#does-one-site-suffice-to-choose-an-origin)
bounds actual half-unit residuals by 4,160. Only the flip product
uses intentional wraparound.

Each eight-lane pair takes 17 arithmetic instructions instead of 24.
Four vector pairs per layer over 42 layers save 1,176 instructions
on a full silent stream. Nothing moves into the reader. The two
new constants cost 32 read-only bytes. Shorter code more than
offsets them. The rotating layout still interleaves outputs after
each layer. The fixed layout still gathers and restores lanes for
the last three layers. Both retain their [original readers](joint.c).

## Accounting

The interval adds solver advances since the last reply, including
initial silence and the final catch-up. The reply counts solver work
from availability through return. The complete elapsed total additionally
charges SSE2 setup, preparation, conversion, polling, delivery, output
checks and terminal integrity scan. Return adds the timed inverse.
The external reference, extra per-tick inspections, changed futures,
instrumentation, build and logging stay outside the primary stream.
The observer cannot reveal the next request to the solver.

The field takes 136 bytes. Four vector registers take 64, general
registers 32, and stack switching and return take 20. Peak solver
space is 252 of 256 clean bytes. No dirty storage is used. The
reference and dispatcher have separate harness memory. Read-only
pages count the entire paired guest image, including both layouts.

| Paired image | Ordinary update bytes | Ordinary read-only pages in bytes | Counted read-only pages in bytes |
|---|---:|---:|---:|
| Previous loop | 1,254 | 45,056 | 45,056 |
| Previous compiled | 8,957 | 53,248 | 53,248 |
| New loop | 1,049 | 45,056 | 45,056 |
| New compiled | 6,989 | 49,152 | 53,248 |

## Checking hard limits without relying on the samples

The [path audit](flags_bound.py) walks captured ordinary instructions.
Allowing the longer origin adjustment on all seven stages yields bounds
of 7,487 and 7,088 for the new fixed and rotating loops, and 6,822 and
6,486 for compiled code. Each includes three instructions at tick zero
and one at finish. An interval can contain at most this full horizon.

In fact the first adjustment must be short. Preparation gives the sum
of incoming minima as the base. Across 64 sites the two opposite
polarities together mismatch at most 64 preferences. The cheaper
polarity costs at most 32 half units above the base, even before
allowing local inversions. The long branch requires more than 32.
Subtracting 54 instructions for that first stage gives exactly the
attained peaks. For replies, the point, minimum and sum maxima are
65, 4,092 and 2,830 for fixed and 78, 4,230 and 2,968 for rotation.
All eight masks can be full. The audit independently reconstructed
origin choices from wide scores and arrivals from each seed. All
480 pairs of interval and reply maxima matched the measured code.

## Evidence and limits

- [Plan](../../../../_research/gates/observer-minimum/025.plan.json)
  frozen at 963294846. Six fresh seeds 26981–26986. Each of four
  families used two opposite timing orders and one counted guest
  per seed. All 72 reduced-priority headless QEMU 10.2.1 boots passed.
  GCC 15.2.0. The [runner](flags_guest.py) recorded 47.86 host seconds
  building and checking, and 83.03 launching through exit. Rechecked
  72 assembly and ELF hash pairs and all 48 ordinary solver paths.
- Each method per pass saw 3,360 original streams across the five laws,
  30 without questions, 41,300 original requests and 69,890 changed
  future requests. All 40,171 eligible answers changed on the stale
  layer. No faults in the 128 scores at every tick, published answers,
  shared prefixes, guards, input or inverse checks.
- [Replay](flags.py) verifies signatures and [costs](flags_costs.json).
  A [second audit](flags_audit.py) reads serial records independently.
  The [speed test](flags_pairs.json) picks the fastest qualifying method
  on each side within each seed and law. This retrospective comparison
  cannot select a policy in advance. Even sparse, the largest apparent
  saving at 6.64%, fell below 5% after its 3.14 percentage point
  uncertainty allowance. Sparse always ran first. Cold execution and
  workload effects are confounded there. The [gate](../../../../_research/gates/observer-minimum/025.result.json)
  stopped local tuning. Instruction limits here apply to these 64-site,
  seven-stage guests. Elapsed ticks give no real-time guarantee.
