# How soon must the field answer?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B deadline.py --verify && python3 -B deadline_audit.py
Research-Gate: diagnostic hard response budgets 021 · stop local tuning

[Interactive deadline chart](deadline.html) · [Costs, worst cases and misses](DEADLINE_TABLES.md) · [Frozen protocol](DEADLINE_PLAN.md) · [Previous comparison](SURPRISE.md)

**A shorter deadline changes which representation costs least.**
At 64 sites the method that switched back to compact phase after a
quiet stage used the least total time. It missed two of 109,977 replies
at a budget of 65,536 ticks. That disqualifies it. Keeping one word
ready per site in mask order answered every request by that deadline.
It cost 15.6% more over the whole stream in the median paired comparison.

The questions and the information needed to answer them stayed the
same. The new constraint was how much work could wait until the question
arrived. In this experiment the observer can force work to move earlier,
even during an interval when no one asks a question.

## Hard elapsed deadlines in QEMU

The clock starts after the current question becomes available. It
stops when the answer has been published and the handler has returned.
A single late answer eliminates the method for that budget. All
questions still run to completion. These ranges cover all nine tested
methods, with one choice per field size and deadline.

| Sites | Allowed guest ticks per reply | Cheapest method with zero misses | Total ticks per stream |
|---:|---:|---|---:|
| 64 | 70,633 or more | Gap, compact after a quiet stage | 108,805 |
| 64 | 37,185–70,632 | Mask, keep words ready | 126,347 |
| 64 | Below 37,185 | None | — |
| 32 | 641,210 or more | Gap | 73,868 |
| 32 | 311,207–641,209 | Mask | 80,904 |
| 32 | 36,149–311,206 | Lag2, at most two unpaid layers | 81,153 |
| 32 | Below 36,149 | None | — |

**These are observed maxima.** The 32-site cases ran first on every
boot. Eight of the nine 32-site maxima occurred on the first job.
For example, mask peaked at 311,207 ticks on tick zero of the first
seed and at most 52,614 on the other five seeds. Translation, scheduling
and execution all contribute to elapsed ticks. No cold starts or
interruptions were removed. The size ordering is confounded with boot
order. The 32-site mask and lag2 total costs were nearly tied. The
elapsed data cannot establish a real-time guarantee for a future run.

## How much work must fit after reveal?

A separate QEMU build counts the guest instructions executed by each
reply. The work budget isolates the geometry from host timing noise.
The table uses measured elapsed totals from the ordinary build for
the cost of each eligible method.

| Sites | Allowed reply instructions | Cheapest method | Total ticks per stream |
|---:|---:|---|---:|
| 64 | 11,549 or more | Gap | 108,805 |
| 64 | 10,920–11,548 | Local, return to phase every stage | 112,460 |
| 64 | 4,260–10,919 | Mask | 126,347 |
| 64 | 3,210–4,259 | Bytes, keep both signed residuals ready | 411,349 |
| 64 | Below 3,210 | None | — |
| 32 | 5,446 or more | Gap | 73,868 |
| 32 | 2,212–5,445 | Mask | 80,904 |
| 32 | 1,674–2,211 | Bytes | 236,356 |
| 32 | Below 1,674 | None | — |

At a 4,096-instruction limit on 64 sites, only bytes qualified.
The word representation stores one smaller cost and a three-way
preference. Bytes stores both signed residuals with eight group
offsets. That cuts the largest observed reply from 4,260 to 3,210
instructions (24.6%). The penalty appears on every clock tick.
Maintaining bytes cost 347,176 ticks per stream in the clock handler,
compared with 64,914 for mask. The median paired total cost was 3.24
times mask at 64 sites and 2.91 times mask at 32 sites.

Fewer instructions do not imply proportionally less time. At 64 sites
the byte policy had one elapsed miss at 65,536 ticks and mask had zero.
There was no elapsed deadline at either size where bytes was the
cheapest eligible choice.

## Comparison and checks

- [Plan](../../../../_research/gates/observer-minimum/021.plan.json)
  frozen at 7d18c3867. Compare all seven [020 methods](SURPRISE.md),
  including two-way switching, with a direct mask layout that never
  defers more than two layers and the [019 byte layout](EVOLVE.md).
  Lag2 advances through tick t−2 before reveal whenever behind.
  Unknown arrival and question, known clock and horizon, no feedback.
  A reply is due before the next tick. No limit was put on the work
  before reveal, and that work appears in total cost.
- Six ordinary and six instruction-counted headless reduced-priority
  QEMU 10.2.1 boots, GCC 15.2.0, seeds 22131–22136. Launch through exit
  took 15.343148 and 14.705973 host seconds respectively. Rotate policy
  order per job and reverse on alternate seeds. Each seed has 112 inputs
  per size, half planted and half uniform. All methods see the same
  inputs and requests. The original sparse, dense, burst and boundary
  laws get equal weight. Stress waits until the last two ticks, then
  asks for a full-mask minimum and sum in alternating order.
- Per policy in each build, 6,720 primary streams, 125 with no requests,
  76,931 primary questions and 125,646 changed-suffix questions. Both
  sets, including stress, determine eligibility. All answers, cut states,
  final scores, guards and inverse recoveries passed. Replacing the field
  by the preceding layer changed all 74,512 post-zero primary answers.
  The observer has no access to the original source after setup through
  the solver interface. The harness retains it for verification.
- [Guest](deadline.c) and [build checks](deadline_guest.py).
  Ordinary elapsed measurements use fenced guest counters. The second
  build counts each straight-line segment on entry in the same response
  assembly, including calls, the stack switch and returns. The meter
  saves EAX in a harness word, updates a separate counter without
  altering flags and restores EAX. It resets after advance. Disassembly
  lengths were checked for both versions. Only the second build's
  instruction counts enter the work budget. No conversion from
  instructions to time is assumed.
- Solver allowance 256 clean bytes including 32 register bytes, **zero
  dirty bits**. Bounds within 224 bytes including the switch were 216
  for preparation, 221 for words, 148 for checkpoint, 208 for opening,
  213 for signed bytes and 152 for phase inverse. Read-only spans
  53,248 ordinary and 57,344 counted, below 61,568. Writable segment
  67,504 bytes includes the verifier, counters and harness stack.
  Dispatch uses that separate stack (reply 28, respond 52, catch-up
  36 bytes nested). Its time counts. No persistent solver state lives
  there. Input and answer ports are eight bytes each, question 24.
- The objective is the median across six ordinary boot means of 448
  streams each, with stress separately itemized. Total includes setup,
  silent polling, every advance and conversion, question generation
  and delivery, publication, answer check, forced finish and terminal
  scan of ports, stack guards and 4,096 tape bytes. The [ledger](DEADLINE_TABLES.md)
  adds optional source recovery and reports all methods. Build, boot,
  oracle, logging, diagnostic inspections, controls and instrumentation
  are outside the primary cost. No per-question choice in hindsight.
- [Verification](deadline.py) reconstructs the questions and checks both
  [serial captures](deadline_boots.json) against explicit scoring and
  independent block enumeration. The [audit](deadline_audit.py) re-parses
  raw time components, peak witnesses and miss counts, then checks the
  [gate evidence](deadline_pairs.json) and regenerates the chart and tables.
  [Decision](../../../../_research/gates/observer-minimum/021.result.json)
  stopped local tuning. Against the alternative with the smallest peak
  instruction count, bytes exceeded the 5% total premium limit in every
  cell. A tighter work deadline can justify the expense only where the
  cheaper representation fails to qualify.
