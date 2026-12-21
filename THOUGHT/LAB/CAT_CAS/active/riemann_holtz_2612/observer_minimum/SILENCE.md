# How much can a different observer save?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify && python3 -B silence_view.py
Research-Gate: diagnostic trial 028 · access changes the cost · stop local tuning

[Interactive measurements](silence.html) · [Frozen protocol](SILENCE_PLAN.md) · [Previous bound](SOURCE.md) · [Standing question](GOAL.md)

**Yes.** On 216 silent cases, keeping a one-bit record of any light
along a path saved 26.0% of total guest ticks against the best tested
terminal sweeps. Asking if two paths reached the same physical state
saved much more while the reached states fit in memory. A direct
breadth-first search captured those savings. Prioritizing recent matches
lost against the strongest direct comparison on every silent stratum.

The question was whether **any future command sequence can light the
lamp**, including the empty sequence. A device can be dark forever and
still have many hidden states. The experiment certifies absence of
observable light. It cannot certify absence of internal information.

## Three ways to observe

The [guest](silence_guest.c) always starts a path at the same source.
There are four commands, a deterministic stationary transition rule
and at most seven distinct reachable future output behaviors. A shortest
path to a light has no repeated predictive class, so six steps suffice.

| On a silent device | Calls | Replayed actions | Internal lamp reads |
|---|---:|---:|---:|
| Final lamp only | 5,461 | 30,948 | 5,461 |
| Any light on a six-step path | 4,096 | 24,576 | 28,672 |
| Exact comparison, 1–7 physical states | 66.9 | 80.1 | 18.0 |
| Exact comparison, 8–16 physical states | 370.9 | 514.4 | 49.7 |
| Exact comparison, 17–20 physical states | 4,259.5 | 24,808.2 | 28,690.6 |

The first two rows give exact counts. Comparison rows are averages for
the fastest direct comparison order per seed and group. Calls include
both lamp and equality requests. Replayed actions include both sides.

**Time.** A latch ORs the start and six subsequent readings into one
answer. Every shorter word is a prefix of a six-action word. All 4,096
paths therefore suffice. With this maximum probe length, every one is
necessary. For each word of length six, a seven-state suffix detector
can light only on that word within the horizon. On an all-zero transcript
any untried word could be that detector. The [audit](silence_audit.py)
checks these alternatives and the shorter exact-word witnesses.

Even allowing longer latched paths leaves a lower bound. Each of the
1,024 words of length five can be the unique word that ever lights.
Each must begin some probe. Each of the 4,096 six-letter words must
also occur as a contiguous window somewhere, or its suffix detector
escapes. Each probe of length L contributes at most max(0, L − 5)
such windows. Thus at least 1,024 resets and 9,216 actions are needed
even without the six-step restriction. This is a lower bound only.

**Relation.** A second sensor can hold the endpoint of one replay
while returning its lamp bit. A comparison replays another path and
returns one bit indicating exact equality with the held endpoint.
The solver receives no state labels. The simulated instrument uses
one clean 32-bit register for its reference. Its exact comparison of
the actual device indices is privileged information. It cannot be
derived by processing the original lamp bit.

The [solver](silence.c) keeps a shortest access path per distinct
endpoint. Equality in a deterministic device implies identical responses
under all continuations. A later visit therefore needs no second
expansion. If the queue empties with every outgoing edge checked, the
collected states are closed and no size promise is required for that
particular certificate. A search stopping at depth six still depends
on the promise. With R physical states fitting the queue, at most
1 + 4R lamp calls and 4R² comparisons suffice. This explains how a
single additional relation can replace exponential path enumeration
when the number of physical states is small.

Every dark fixture here has just **one** predictive class. Equality
can distinguish physical states that an ideal predictive observer
would merge. On finding a seventeenth distinct endpoint, this specific
implementation pays for the attempted search and a complete early-exit
latch sweep. Sixteen is an implementation choice. It is not a lower
bound on what 256 clean bytes can accommodate. No optimization of
the fallback followed the frozen trial.

## Full QEMU cost per decision

Each column gives arithmetic mean guest ticks. Within each sensor
column, take the faster direct option per seed and stratum after
averaging complementary orders and summing twelve cases. This
retrospective selection favors the direct baseline. The best direct
column for each row is bold. Indexed access is a separate control.

| Cases | Terminal | Path latch | Exact comparison | Recent first | Raw indexed |
|---|---:|---:|---:|---:|---:|
| Dark, 1–7 states | 928,243 | 694,115 | **12,342** | 19,300 | 11,244 |
| Dark, 8–16 states | 922,761 | 678,984 | **51,094** | 60,516 | 1,184 |
| Dark, 17–20 states | 895,222 | **658,950** | 1,039,300 | 1,042,101 | 1,555 |
| Light at depth 2–6 | 215,795 | 134,455 | **8,125** | 6,876 | 1,888 |

For 1–7 and 8–16 states the ratios of mean terminal to comparison
ticks were 75.2 and 18.1. After overflow the direct comparison with
fallback took 57.7% more time than the path latch. The overflow path
used the early-exit latch, which cost more on silent paths than the
unrolled full latch. These ratios describe these exact implementations.
The cost of sampling a lamp on a different instrument can change them.

The fastest terminal option consumed 197,728,314.5 ticks across the
order-averaged dark cases. The full latch used 146,307,527.5. The latch
saves 25.0% of calls and 20.6% of actions while sampling the lamp 5.25
times as often. Holding everything else fixed, **10.26 additional ticks
per lamp sample** would erase its aggregate saving. This sensitivity
calculation uses the measured difference divided by 216 × 23,211
extra samples. It is not a measured hardware threshold. The unrolled
latch and looped endpoint replay also differ in code shape.

## What the direct solver captured

Both the direct and adaptive algorithms could use all three sensor
interfaces. Direct took the fastest of short-first and long-first
terminal scans, unrolled and early-exit latches, and oldest-first and
newest-first endpoint comparisons. Moving a matching representative
to the front is the adaptive intervention. The registered gate compares
it against the full direct menu. Ratios are paired medians over six
seeds. Spread is the maximum absolute deviation about the median.

| Cases | Recent first / direct | Spread |
|---|---:|---:|
| Dark, 1–7 | 1.219 | 3.009 |
| Dark, 8–16 | 1.183 | 0.091 |
| Dark, 17–20 | 1.581 | 0.012 |
| Positive | 0.846 | 0.026 |

The first group includes cold translation. Its first paired ratio was
4.228. All observations remain included. The positive row cleared the
5% timing margin. Finding a signal early and proving silence have
different costs. The [matched gate](silence_pairs.json) stops local
tuning. No general speedup beyond direct search was established.

The indexed control can read labeled graph edges directly and uses
bitsets for reachability. It dispenses with replay. If those labels
are available to the solver, this simple method is the relevant
baseline. Giving it that access changes the observation contract.

## Checks and accounting

- [Plan](../../../../_research/gates/observer-minimum/028.plan.json) at
  c1f1d3922. Six seeds 30701–30706. Twelve reduced-priority headless
  QEMU 10.2.1 boots with GCC 15.2.0. Each timing image has a separate
  metered partner with identical solver object bytes. Both orders plus
  a hidden-state permutation with complemented guards ran on each.
  Cold starts included. Time includes initialization, replay, internal
  samples, reference storage, comparisons, cleanup, publication and
  checking. Metering, guard scans, independent oracle and serial logging
  stay outside primary timings.
- All 12,096 in-contract verdicts from the seven restricted policies
  were correct. The separate indexed control also passed. Replacing
  physical equality by lamp equality missed all 72 positive fixtures.
  The eight-state chain lights first at depth seven. All depth-limited
  methods missed it as expected, and indexed search found it. No claim
  extends to unbounded devices from the six-step observations.
- [Runner](silence_run.py) and [fixtures](silence_cases.py). Zero dirty
  bits. The conservative clean bound is 216 bytes for timing and 220
  for metering. This charges 80 for paths and order, 32 for general
  registers, 12 for the reference, mode and device pointer, and up to
  96 for nested frames. Both images occupy 12,288 read-only bytes,
  including 9,800 fixture bytes. The 16,516-byte writable segment
  includes the 16 KiB reserved stack and separate harness counters.
  The harness checks 1,024 guard words. This is software separation
  within a guest. No physical calibration or external probe is assumed.
- Shared host costs were 0.018 seconds for fixtures, 1.589 for build
  and static checks and 4.136 from launch through exit across all boots.
  [Replay](silence.py) checks [raw captures](silence_boots.json) and
  [full costs](silence_costs.json). It reconstructs the reachable graph,
  verifies the behavior bound and independently replays explicit paths,
  sample counts, action counts, comparison counts and trace fingerprints.
  The visual summarizes the verified ledger. Run both REPRO commands
  here for offline checking.

The open distinction is now precise. Changing when a bit is sampled
lets one path cover several questions. Comparing two endpoints can
remove all continuations of a repeated state. A cheaper substitute
for exact physical equality would need a reason that every accepted
match preserves future outputs. Lamp agreement alone failed that test.
