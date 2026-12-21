# One starting point is enough under a size bound

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify && python3 -B source_silence.py
Research-Gate: diagnostic trial 027 · conditional exact learning · stop local tuning

[Explore the return and cost](source.html) · [Standing goal](GOAL.md) · [Frozen design](SOURCE_PLAN.md) · [Previous reset experiment](DISCOVER.md)

**The learner discovered its own access paths on all 144 primary
cases.** Every observation began at the same source and returned one
bit after a word chosen by the learner. No other starting position,
path, state identity, reverse action, supplier of counterexamples or
equivalence check was available to the solver. The sensor then went
offline. All 1,909,440 primary output checks passed, and a product
search verified each learned model for every possible continuation.

I replaced the supplied cover with a public ceiling of **seven distinct
reachable future behaviors**. Two positions count as one behavior if
no finite command sequence, including the empty sequence, separates
their outputs. The true count is hidden. The device is stationary and
deterministic. This is a smaller test than [026](DISCOVER.md), where
17 prepared handles were available. The ceiling is a promise. The
learner cannot establish it by waiting for a signal.

## What actually changed on Compass's ring

The [Compass counterexample](../../../../_refactor/handoffs/COMPASS-20261221021803.md)
had the same short transcript as a device that permanently extinguishes
the signal. Even [transferring a learned rule](../../../../_refactor/handoffs/COMPASS-20261221024231.md)
can produce false closure. Here the [fixtures](source_cases.py) come
from the actual Compass ring, eraser and two four-position paths. Other
fixtures add longer paths, rings, general transitions and delayed returns.
Only the hidden simulator receives the device table. An adapter enumerates
the finite Compass vectors to implement the sensor. No list of source
words or answers is prepared for learning.

After one and two actions the seven-cycle reads zero in both cases.
The learner found a question that separated these histories. Five more
actions leave the first history dark and bring the second home.
It installed a new class and used its new tests to find further errors.

| Adaptive search on the seven-cycle | Cumulative probes | Actions replayed |
|---|---:|---:|
| First opposite bit found | 2 | 1 |
| First false transition found | 2,391 | 12,524 |
| Next false transition | 2,410 | 12,640 |
| Third | 3,200 | 19,020 |
| Fourth | 3,229 | 19,253 |
| Fifth | 3,259 | 19,525 |
| Seven behaviors certified | 3,272 | 19,612 |

Two direct searches also needed 3,272 probes. Comparing only against the
ascending search at 8,540 would exaggerate the benefit of adaptive order.

**What breaks without the bound?** The eight-cycle and eraser produced
identical training transcripts for the same policy, all 9,558 probes and
59,621 actions, checked word by word in replay. The eight-cycle lit on
action eight. Its two-state model made 136 errors in 1,105 outputs on
every negative-control run. More generally, take the longest probe used
before a learner stops on erasure. A longer directed ring agrees on the
whole transcript, including the choices of an adaptive learner. Their
futures differ. No finite exact stopping rule works for this unrestricted
class with only terminal-bit access.

## Why the stopping rule works

The [guest](source.c) stores a binary decision tree of suffix questions.
Each leaf has a word from the source that reaches a representative of that
leaf. It first looks for an answer opposite to the source bit through
length six. If one exists it has a shortest path without repeated
predictive states, so this suffices. If none exists the answer is constant.

With r distinct representatives and bound M, assign each representative
and its four immediate successors a leaf by running the current questions.
This gives a proposed transition table. For every representative, check
that the measured leaf agrees with the table after every word through
length **M − r + 1**. One-step words are covered by construction.
A first edge that literally produces another representative word can
be skipped because the remaining check has smaller depth.

* **Progress.** Take a shortest failing word a followed by v from
  representative p. The proposed first successor has representative b.
  The shorter check from b on v passed. Thus pav and bv land in
  different measured leaves. A question q at their first differing
  branch gives opposite answers. The previously merged words pa and b
  can be separated by v followed by q. Keep pa, add that question and
  retest only edges entering the affected leaf. Earlier distinctions
  survive. Each such step increases r and r cannot exceed M.
* **Closure.** Every reachable predictive state is within M − r steps
  of a representative. A shortest path from the set has no repeated
  state and no later representative. The extra step checks each
  outgoing action of that state. Thus the leaf of every successor is
  determined by the current leaf and the action. Induction gives correct
  predictions for arbitrary continuations. Distinct leaves have an
  actual separating word, proving minimality in predictive states.

This proof concerns deterministic finite behavior. It says nothing
about optimal encoding or time. The packed implementation uses two
bits per action plus a terminator. The first other representative needs
at most six actions, each later access adds one. For the longest test
the extra suffix lengths sum to at most 5 + 4 + 3 + 2 + 1 = 15.
The largest access plus challenge uses at most 12 actions. Each half
of a probe fits its 32-bit word. The learner retires its questions and
access words before processing the future streams.

## An exact price for proving silence

Consider the device that is always dark, including at the start. For an
alphabet of size k and ceiling M, the minimum number of terminal-bit
queries on this device is the sum of k to the power j for j from zero
through M − 1. The minimum total actions sum j times k to the power j
over those same lengths. These lower bounds hold even with unlimited
private storage and computation.

1. Every word of length j below M − 1 must be tried exactly as a query
   at least once. An alternative machine can light only on that word,
   using j + 1 matched-prefix states and one dead state. Any other
   query would miss it, including a longer query starting with that word.
2. For each word of length M − 1, some query must end with that word.
   A machine with M states can remember the longest prefix of that
   word matching a suffix of the input and light on a full match.
   One long query covers only one such suffix. No shorter query covers
   any. On the all-zero transcript adaptive choices cannot change this.
3. Querying every word through length M − 1 attains both bounds.
   Any reachable light has a simple shortest path of at most M − 1.

| Ceiling with four actions | Minimum readings | Minimum actions | Evidence |
|---|---:|---:|---|
| 7 | 5,461 | 30,948 | Proof and QEMU |
| 8 | 21,845 | 145,636 | Proof only |
| 17 | 5,726,623,061 | 89,717,094,628 | Proof only |

The [executable check](source_silence.py) builds all 5,461 alternatives
for M = 7, checks the transition constructions and matches the optimal
schedule to 72 guest transcripts. The lower bound is specific to
certifying the all-dark device under this interface. A sensor reporting
intermediate bits, for example, changes the argument.

## Full comparison

Both sides receive the same source, measurement, size bound, transition
cache, decision tree, pruning and shrinking proof horizon. Direct searches
use ascending order, reverse order or repeated letters first. Adaptive
search favors the newest representative and the action implicated in
the last correction. The comparator is the fastest of the three direct
orders per seed and family, chosen in hindsight. It is a strong tested
baseline, not a proof of optimality. All arms learn the representation.
The timing question isolates ordering.

| Family | Direct ticks | Adaptive ticks | Paired adaptive / direct | Spread |
|---|---:|---:|---:|---:|
| Paths | 322,690 | 352,956 | 0.9973 | 0.7092 |
| Rings | 1,890,010 | 1,903,067 | 1.0114 | 0.0302 |
| Mixed | 367,685 | 370,005 | 1.0130 | 0.0385 |
| Delayed | 2,166,479 | 2,193,116 | 1.0160 | 0.0662 |

Ticks are arithmetic means per device. Ratios are medians of six paired
family totals after averaging opposite orders. Spread is maximum absolute
deviation in ratio units. Paths always ran first, with cold starts retained.
One path ratio reached 1.7066. No family cleared the registered 5%
time margin after uncertainty. The [gate](source_pairs.json) stops tuning.

| One order-averaged primary pass | Selected direct | Adaptive |
|---|---:|---:|
| Terminal readings | 359,787 | 364,198 |
| Commands replayed to acquire readings | 2,386,410 | 2,425,819 |
| Initialization, measurement, learning, certification, retirement (ticks) | 155,875,542.5 | 158,292,882 |
| Offline request delivery, prediction, publication and checking (ticks) | 15,011,584.5 | 15,196,325.5 |
| Total guest ticks | 170,887,127 | 173,489,207.5 |

Thus the adaptive order used 1.52% more elapsed ticks on the aggregate.
The [complete ledger](source_costs.json) includes every arm, opposite
order, guard control, disagreement witness and cost. Each trial has
17 streams with 64 commands and an initial output per stream.
The primary cases include repeated topologies with new orderings and
streams. They are not 144 independent designs.

## Verification and limits

- [Protocol](../../../../_research/gates/observer-minimum/027.plan.json)
  frozen at 855a09bae. Six headless reduced-priority QEMU 10.2.1 boots,
  seeds 29321–29326, GCC 15.2.0. The [runner](source_run.py) measured
  0.017 seconds for shared fixtures, 0.755 for building and checking,
  1.813 from launch through exit. This includes the additional control
  runs and serial emission. Independent host replay, source generation,
  test oracle construction, guard scans and serial logging are outside
  guest task ratios. Each training probe replays the full word from zero.
- Peak solver space is **252 of 256 clean bytes**. The arrays use
  91 bytes plus one alignment byte, general registers 32 and the deepest
  stack 128 including the sensor. Zero dirty bits. The image occupies
  4,096 read-only bytes including 1,120 bytes of hidden fixtures. The
  writable segment spans 18,860 bytes including solver arrays, harness
  ports, counters, expected answers and 16 KiB reserved stack. The
  [instrument](source_guest.c) maintains separate write-only telemetry
  and checks 1,024 guard words. Isolation is by software interface,
  separate compilation and symbol checks in a shared address space.
- [Host replay](source.py) verifies [serial records](source_boots.json).
  The [independent audit](source_audit.py) checked each reachable pair
  of device and predictor states, recomputed minimal class counts by
  backward distinguishability and reconstructed 2,208 primary split
  witnesses across the four policies, counted once per seed and panel.
  Trace fingerprints supplement full model and transition checks.
  New command streams and complemented guards left learning unchanged.
  The six-state twins collapsed to three behaviors. Only the deliberate
  eight-cycle control failed. Run the REPRO commands above from here.

The open question is which additional observable can reduce the cost
of ruling out a hidden return. Any next study must charge for that
observable and give the direct learner identical access. A larger bound
alone makes the silent case exponentially dearer.
