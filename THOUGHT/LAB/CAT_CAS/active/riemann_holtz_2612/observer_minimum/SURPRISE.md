# When the next observation is a surprise

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B surprise.py --verify && python3 -B surprise_audit.py
Research-Gate: diagnostic hidden observation trial 020 · stop local tuning

[Previous experiment](EVOLVE.md) · [Frozen protocol](SURPRISE_PLAN.md) · [Guest](surprise.c) · [Full timing ledger](SURPRISE_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/020.result.json)

**Yes, the field can change representation online.** It stayed exact
through 73,930 surprise requests per method. The cost of switching
depended on whether another question arrived soon enough to reuse
the work. The best two-way policy for an equally mixed workload
saved a median 2.9% against the best single direct policy across six
paired QEMU boots. The registered 5% test failed in every workload.

## What the observer can see

The [same autonomous evolution](EVOLVE.md#the-actual-movement) runs from
stage two to stage nine. On each clock tick the solver acts first.
Then the harness reveals either silence or one question about the current
layer. The question asks for a signed score, the minimum and its winning
tag over a fresh eligible set, or a sum over that set. The answer must
arrive before the next tick. At the end all 2N exact scores must be
available even if nobody ever asked. Every method knows N, the current
tick and the horizon. None receives the future or the schedule label.

For example, take 32 sites and requests at ticks 2, 4, 5 and 11.
The first request inside a stage forces expansion at tick 2. The next
one reuses the detailed scores. At the boundary at tick 5, **local**
returns to compact form and answers through tiles. **Gap** still has
detailed scores and advances one layer. No interior question arrives
at ticks 6 through 9. At tick 10 gap can compress the completed stage
from tick 5 and leave the next one implicit. At tick 11 it must expand
again. **Sticky**, the strongest single direct policy on the mix,
keeps the detailed state after tick 2 and catches up on demand.

The representation adapts to time and past demand. The current question
selects what to read. The policy makes no prediction about its type.
The field can be exact even when some of its values still cost work to
expose. This distinction matters if an observer imposes a deadline.

## How the comparison works

- **Eager and mask** update a word per site on every layer, in natural
  or eligibility-mask order. **Lazy** uses the latter layout and delays
  layers until an observation or the final tick.
- **Checkpoint** carries the preceding stage's ternary preferences in
  two bit planes and the sum of the minima in 24 bytes. At a boundary
  it reads through tiles. For every interior question it expands, pays
  for all pending layers and returns immediately to compact form.
  **Sticky** makes this expansion permanent on first interior demand.
  All five direct methods can reuse information across questions.
- **Local** reuses an expansion within a stage. The checkpoint's signs
  fit in 16 bytes. After j interior layers the common base has doubled
  j times. Shifting it back recovers the saved sum exactly before the
  next normalization. **Gap** carries words across busy stages. It
  collapses them to preferences and a sum after an entire stage with
  no interior request. A one-byte cursor records progress or compact
  mode. Across the primary streams gap expanded 6,076 times and
  compacted 3,322 times. Local did each 18,815 times.

## Registered comparison

For each boot and workload, divide the fastest two-way total by the
fastest of the five direct totals. These are retrospective envelopes.
Neither solver gets to pick a method by looking at a completed stream.
Spread is the largest absolute deviation from the six-boot median.
A pass required median plus spread at most 0.95 in every cell.

| Hidden timing | 32 sites, ratio ± spread | 64 sites, ratio ± spread | Two-way wins / 12 |
|---|---:|---:|---:|
| Sparse | 0.967 ± 0.120 | 0.980 ± 0.058 | 8 |
| Dense | 1.043 ± 0.033 | 1.034 ± 0.019 | 0 |
| Bursts | 0.989 ± 0.025 | 0.979 ± 0.022 | 9 |
| Boundary favored | 0.994 ± 0.038 | 0.987 ± 0.026 | 7 |

Dense requests reward doing the work immediately. Gap compacted just
18 times in 1,344 dense streams. Bursts provided 1,255 opportunities
to compact over the same number of streams. Sparse and boundary-heavy
cases often favored returning to a checkpoint sooner.

## One policy without a schedule label

This secondary analysis gives each size and law equal numbers of
streams. It sums the 896 stream costs for each method in a boot before
choosing the fastest direct method. Sticky won among the direct methods
in all six boots. Gap beat it in all six, saving 0.75% to 9.66% with
a median of 2.90%. Allowing separate direct choices for each visible
size still gives a median saving of 2.90%. Allowing separate direct
choices for every size and hidden law in hindsight makes gap **2.18%
slower** in the median. The workload mixture matters.

| Fixed policy | Total ticks per stream | With inverse | Service p95 upper edge |
|---|---:|---:|---:|
| Mask | 96,276 | 110,293 | 3,072 |
| Sticky | 89,324 | 102,884 | 8,448 |
| Local | 90,608 | 100,874 | 6,912 |
| Gap | 86,452 | 98,684 | 6,912 |

Totals are medians of boot means. Savings use paired ratios. P95 pools
requests in 256-tick buckets from delivery completion to answer,
including catch-up. Mask keeps response time low at the cost of
updating through silence. Relative to the best fixed direct choice,
gap saved 3.31% on task time alone and 3.92% including inverse recovery.
No extrapolation to physical hardware or other request distributions.

## Verification and cost boundary

- [Plan](../../../../_research/gates/observer-minimum/020.plan.json)
  committed at e30e1c2ca. Six reduced-priority headless QEMU 10.2.1
  boots, GCC 15.2.0, seeds 20951–20956. Launch to exit totaled
  9.482509 host seconds. Order rotated and reversed on alternate boots.
  [Runner](surprise_guest.py) and [raw serial records](surprise_boots.json).
- 1,344 input jobs, half uniform and half planted, each matched across
  four hidden laws. Of 5,376 streams, 103 had no requests. There were
  24,494 point, 24,284 minimum and 25,152 sum queries. A stale layer
  changed all 71,527 post-zero answers. Even ignoring score growth,
  the winning tag changed in 19,341 of 23,484 post-zero minima (82.4%).
- A second pass inverted tape guards and complemented arrivals after
  a hidden cut with fresh suffix questions. All 102,988 control answers
  per method passed. The guest compared live state at the cut, checked
  each answer against a wide reference, inspected every final score
  and recovered the input without rereading it. Zero faults in 75,264
  executions. [Replay](surprise.py) checks hashes, questions, costs and
  [gate evidence](surprise_pairs.json). The [independent audit](surprise_audit.py)
  reconstructs layers from stage starts using enumerated blocks,
  checks both stream signatures and derives switches from arrival times.
- Total charges clearing, setup, polling on silent ticks, dispatch,
  question generation and delivery, switching, all updates, readout,
  output comparison, forced finish and one final integrity scan of input,
  answer, stack guards and all 4,096 tape bytes. Inverse cost is separate
  and also shown added to total. The [ledger](SURPRISE_TABLES.md) breaks
  out all seven methods. Excluded are fixture creation, oracle work,
  instrumentation and logging, diagnostic inspections, control reruns,
  builds, boot and shared table generation (about 0.17 host seconds to
  regenerate and check separately).
- **Zero dirty bits** in every method. The common solver budget is 224
  bytes for workspace and kernel stack plus 32 register bytes. Maximum
  bounds in bytes including the stack switch were 216 for preparation,
  221 for words, 148 for checkpoint, 208 for expansion and 152 for
  inverse. Shared read-only image 53,248 of 61,568 bytes, including
  34,010 bytes of score and transition tables.
- The 256-byte figure covers the solver kernel. The writable guest
  segment is 72,880 bytes including the reference trajectory, logs,
  guards and harness stack. Dispatch runs on that separate stack with
  up to 52 bytes for respond plus 36 for nested catch-up. Its time is
  charged. No policy history lives there between calls. Input and
  answer ports use eight bytes each and the question port uses 24.
  This is not a claim that the entire guest runs in 256 bytes.

Stop local tuning. The result covers discrete observations with time
to finish each reply. The observer never changes the trajectory.
A deadline shorter than the time to expand, or a question whose answer
changes the next movement, would change which work can safely wait.
