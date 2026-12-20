# Two deadlines change what the field must keep ready

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B dual.py --verify && python3 -B dual_audit.py
Research-Gate: diagnostic joint deadline trial 022 · stop local tuning

[Interactive budget map](dual.html) · [Full ledger and peak witnesses](DUAL_TABLES.md) · [Frozen protocol](DUAL_PLAN.md) · [Reply-only comparison](DEADLINE.md)

**A field can meet either deadline separately and miss the pair.**
At 64 sites, two methods fit 10,000 advance instructions per interval.
Five fit 5,000 instructions per reply. None of the eleven fit both.
The former keep a compact phase checkpoint. The latter maintain detailed
scores before the question arrives. The observer can demand information
faster than a checkpoint can expose it while allowing too little time
between questions to keep those scores ready.

## When work has to happen

On each tick the clock advances first. The harness then reveals either
silence or a point, eligible minimum or sum question. A reply is due
before the next tick. The primary interval budget adds all solver
advances since the last reply, through the advance just before the next
question. It resets on a reply. Count from setup to the first reveal
that requests an answer, and after the last response through forced
completion. The alternative single-step budget resets every tick.
A final catch-up is itself an advance. No late reply was dropped.

The two peaks need not occur on the same input. One method must survive
both limits across all schedules, including the stress test and changed
futures. The limits are swept offline over actual QEMU maxima. No
question, clock law or future outcome guides policy selection during
a stream. Under each pair, pick the lowest median elapsed cost per
stream among methods with zero violations. The map shows all thresholds
where that choice changes.

### 64 sites, guest instructions

| Advance instructions per interval | Reply instructions | Cheapest eligible policy | Total ticks per stream |
|---:|---:|---|---:|
| 16,000 | 12,000 | Gap, stay detailed until a quiet stage | 119,801 |
| 10,000 | 12,000 | Local, return to phase each stage | 122,960 |
| 10,000 | 5,000 | None | — |
| 37,200 | 5,000 | Anchor, choose a safe origin from one site | 128,962 |
| 38,000 | 5,000 | Fused, maintain the exact floor | 128,846 |
| 65,000 | 4,000 | Bytes, keep both polarities ready | 187,882 |

For a 5,000-instruction reply the smallest observed qualifying interval
was 37,135. For a 10,000-instruction interval the cheapest qualifying
reply bound was 10,920. At 32 sites the corresponding tradeoff appears
at a 7,000-instruction interval and a 2,500-instruction response.
Local requires 6,414 and 5,446 respectively. Anchor requires 17,045
and 2,212.

**Per step gives a different answer.** At 64 sites a 1,100-instruction
step and 5,000-instruction reply admit fused and anchor. Fused peaked
at 1,036 for one advance, but at 37,531 across a silent interval.
Both methods reached their cumulative peaks on seed 23311, sparse
job 6, which had no questions. Gap peaked on job 52 after a single
question at tick 1. In a continuous service without a terminal field
requirement these boundaries could change.

### 64 sites, elapsed QEMU guest ticks

| Advance ticks per interval | Reply ticks | Cheapest eligible policy | Total ticks per stream |
|---:|---:|---|---:|
| 400,000 | 250,000 | Gap | 119,801 |
| 200,000 | 300,000 | Sticky, expand permanently on first interior request | 121,225 |
| 400,000 | 150,000 | None | — |
| 450,000 | 150,000 | Fused | 128,846 |
| 700,000 | 50,000 | Mask, immediate words in eligibility order | 131,591 |

At 32 sites a 100,000-tick interval with 65,536 ticks to reply selected
anchor. Tightening the interval to 90,000 while keeping the same reply
limit left no eligible method. Allowing 100,000 for the reply then
admitted lag2, the direct layout that carries up to two pending layers.

These are **observed** elapsed deadlines. The ordinary guest clock
includes translation and host scheduling. We alternated the size that
ran first and retained cold jobs, but early jobs still set many peaks.
Instruction budgets count work in a separate build. They do not imply
a fixed number of elapsed ticks. Neither measurement proves a bound
for an untested future, and these methods do not exhaust all algorithms.

## Does one site suffice to choose an origin?

The [previous immediate reader](SURPRISE.md) stored the smaller cost
at each site in half units above a common base, plus a digit indicating
the winning polarity or a tie. At each stage end it scanned for the
minimum and then subtracted it in a second pass. We tested two ways to
avoid those passes without changing the reader.

- **Fused direct baseline.** At the final layer, a pair with minima x
  and y produces two minima. At least one is x+y, because one output
  can pair the two preferred polarities. Track the minimum such sum
  while writing the outputs. Keep it in four spare bytes until the
  first layer of the next stage.
- **Anchor.** Let r be the smaller residual at site zero at the start
  of the stage. Use max(0, r − N/2) as the common floor. In a completed
  stage all incoming minima contribute once to every output. For each
  frequency, the two opposite polarities mismatch at most N incoming
  preferences between them. Choosing the cheaper polarity adds at most
  N/2 half units. Additional permitted local inversions can only lower
  that cost. Thus the first site's minimum lies at most N/2 above the
  global minimum. The chosen floor never exceeds any site's minimum.

If the chosen floor is h, add 4h to the doubled absolute base and
subtract 2h from each new pair's half-unit residual. This preserves
every absolute answer. After the shift, site minima are at most N half
units above the new origin. The other polarity costs at most one extra.
Even N(N+1) fits in the 14 available bits. The independent audit found
a largest half residual of 2,777 and first-site excess of 15 at 64
sites. The guest also checked both new layouts against every layer's
wide reference during silence.

| Sites | Prior mask peak step | Fused step | Anchor step | Both reply peaks | Anchor vs fused paired total |
|---:|---:|---:|---:|---:|---:|
| 32 | 798 | 556 | 550 | 2,212 | 1.0% less |
| 64 | 1,422 | 1,036 | 1,030 | 4,260 | 1.0% more |

Step and reply values are guest instructions. Total differences use
the median of paired boot ratios on the equal mix. The registered
ceilings were 2,500 and 4,600 instructions. Fused was the strongest
alternative on peak advance in every registered cell. Anchor saved
six instructions at both sizes, 1.08% and 0.58%. Its small advantage
can change eligibility in a narrow range. It missed the 5% minimum
useful effect everywhere. **Stop local tuning.** Most of the peak
reduction was available to the direct algorithm.

## Accounting and replay

- [Plan](../../../../_research/gates/observer-minimum/022.plan.json)
  frozen at 182854e3d. Six ordinary and six counted reduced-priority
  headless QEMU 10.2.1 boots using GCC 15.2.0 and seeds 23311–23316.
  Launch through exit totaled 17.369693 and 18.561292 host seconds.
  The [guest](dual.c) reuses the [nine previous methods](DEADLINE.md),
  exact stage-two to stage-nine trajectory and request interface.
  Rotate order per job and reverse on alternate seeds.
- Per policy in each build, 6,720 primary streams including 105 empty
  ones, 76,838 primary questions and 127,729 controls. All answers,
  prefix states, final scores, inverses and integrity checks passed.
  The stale layer changed all 74,513 post-zero primary answers.
  The control changes arrivals and questions after a shared cut and
  inverts the tape guards. Stress asks for a full-mask minimum and
  sum after silence. The four original hidden laws have equal weight
  in the cost objective. The ledger also gives stress costs separately.
- Paid total includes clearing and setup, advance, silent polling,
  delivery, every conversion and reply, output checks, exact finish
  and a terminal input, answer, stack and 4,096-byte tape scan.
  Optional inverse is timed separately and also shown added. Setup,
  external delivery, polling outside the advance handler and validation
  count in total only. The interval is cumulative solver time, excluding
  time spent waiting for or generating external events. Oracle, extra
  inspections, builds, boots, logging, controls and metering are outside
  primary totals. This is an eligibility test with fixed policies, with
  no runtime scheduler or deadline enforcement overhead assumed.
- Equal solver kernel allowance of 256 clean bytes including 32 register
  bytes. **Zero dirty bits.** Within the other 224 bytes, stack and
  workspace bounds include 216 for preparation, 221 for the word paths,
  213 for signed bytes and 197 for the new update. The shared read-only
  spans were 57,344 ordinary and 61,440 counted, below 61,568. Writable
  guest spans were 67,440 and 67,472 bytes including oracle, logs,
  timing and separate dispatch stack. Its time counts. No policy history
  lives there across ticks.
- [Build checks](dual_guest.py) verify stack, memory, branches and the
  instruction counter against disassembly. [Replay](dual.py) checks
  [raw captures](dual_boots.json), fresh questions, answer digests,
  peak witnesses, [costs](dual_costs.json) and [evidence](dual_pairs.json).
  [Audit](dual_audit.py) reconstructs the origin bound independently,
  re-parses timing and work, and checks all pairs of observed thresholds
  against the cheaper eligible sets. [Gate decision](../../../../_research/gates/observer-minimum/022.result.json).
