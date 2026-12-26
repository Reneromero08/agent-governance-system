# A reading that tells the Compass where to look

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe

**An observation can be worth nothing for the immediate decision and
still be the only optimal kind of first move.** In this 22-position
clock experiment that happens on 132 of 2,048 possible initial records.
Those records carry **62.31%** of the probability. They have a simple
shape. The first eleven readings form a ring with one, two or three
hits, all isolated. In every such case the best two-probe strategy has
to recheck a miss next to a hit. Its reply selects the last measurement.

[Protocol](PROTOCOL.md) at `5354bbb9` · [Search](planning.json) and
[deadline protocol](DEADLINES.md) at `1e5b786f` · [Local rule](local_rule.py) ·
[Derivations and checks](METHOD.md)

## Try the case with one hit

Go clockwise around positions 0, 2, …, 20. Say the only hit was at 2.
Every odd position has the same 19.6733% probability of a hit next.
Yet a hit at 21 would leave the proposed bet worth −0.081834 units.
A hit at 1 would make it worth +0.002719. The difference is what each
observation says about **adjacent** high positions.

* With **one** probe left, sample 1 or 3. Buy only on a hit.
* With **two** probes left, first revisit 0 or 4. Choose 0 by the
  shortest wait. If it hits, inspect the gap at 1 between 0 and 2.
  If it misses, switch to the other side of 2 and inspect 3.
  Buy only if that last probe hits.

If the first probe were the last, revisiting 0 would earn zero.
Its usefulness comes from letting the second choice depend on the
first reply. Here the best pair chosen in advance earns 0.002471.
Feedback earns 0.002670. [Paid history 2](policies.jsonl#L3) ·
[Exact branch values](rule.json) · [Independent control](ghost.json)

## The experiment

The [missing ticks study](../missing_ticks/README.md) exhibited two
different clocks that look the same forever when sampled every other
tick. Here the observer controls the wait. Its question always starts
with symbol 0. It sees a hit if the partner is 1 or 2. A high position
produces a hit with probability 30/67 and a low one with 2/67.
Every reply is noisy. All 319,770 aligned words with eight high
positions have equal prior weight. The observer knows this family
and the measurement law. It sees no true modes.

The decision concerns a **new random start on the same clock**.
Given pair (0,1) followed one tick later by first symbol 0, pay one
unit for eleven back if the next partner is 1, or decline. This
replaces the earlier 20-draw game. No observer staying on the initial
rhythm can earn positive expected net payoff under this prior, even
with perfect readings. The [passive bound](METHOD.md) explains why.

| Policy after eleven replies | Extra probes | Mean extra ticks | Expected net units | Buy on favorable word | Buy on unfavorable word |
|---|---:|---:|---:|---:|---:|
| Keep every other tick | 2 | 4.00 | 0 | 0% | 0% |
| Best fixed wait | 1 | 1.00 | 0.000659 | 3.30% | 1.61% |
| Most balanced split | 1 | 1.0006 | 0.000659 | 3.30% | 1.61% |
| Choose wait from the record | 1 | 6.85 | 0.004564 | 11.13% | 4.85% |
| Best fixed pair of waits | 2 | 5.00 | 0.001664 | 4.64% | 2.09% |
| Choose both waits from the record | 2 | 13.53 | 0.007354 | 9.95% | 3.57% |
| Choose the second after the first reply | 2 | 14.44 | **0.007737** | 13.48% | 5.35% |

These are unconditional rates per opportunity. Favorable words make
buying profitable in expectation. Individual tickets can still lose.
The sensor cannot certify the sign with zero error in any finite
number of readings. The search optimizes money with a fixed number of
probes. It charges no waiting fee. The best one-probe result is 6.92
times the fixed value, an increase of only 0.003904 units. The
balanced rule restricted to odd slots ties the fixed rule. [Audit](audit.json)

## What changes when we match time

The best feedback pair earns **5.20% more** than the best pair
planned after seeing the initial record. It does so by waiting
0.91 ticks longer on average. Three checks separate timing from
access to the replies.

1. At equal hard deadlines, feedback ties the planned pair at 2, 3
   and 4 ticks. It strictly wins at every limit from 5 through 44.
   The single probe benefits from the initial record starting at 3
   ticks. [All 65 comparisons](deadlines.json)
2. Borrow the waits from an independent case while retaining the
   actual replies for the final decision. This preserves the entire
   distribution of waits. Values fall to 0.000659 for the single probe,
   0.001346 for the planned pair and 0.000810 for feedback.
3. Keep the actual initial record and first wait. Use an independent
   draw with the same conditional hit probability to select the last
   wait. Keep both real replies for the purchase. This preserves
   the schedule distribution **within each initial record**. Value
   falls from 0.007737 to 0.006299. The real reply guides the choice
   of measurement as well as the purchase. [Additional analysis](ghost.json)

The deadline and independent-case controls were specified after the
main scores. The within-record control and the [ring rules](METHOD.md)
were derived subsequently on the same population.

## How much of the clock has to be learned

A separate ideal instrument reveals high or low without error.
Even after all eleven even positions are known, 312,180 of 319,770
words still share their readings with a word requiring the opposite
decision. With this instrument the costs to finish are exact.

| Task | Mean additional readings | Minimized worst case |
|---|---:|---:|
| Choose the next position using replies | 3.581 | 7 |
| Plan an order after the initial readings and stop on unanimity | 3.638 | 7 |
| Check the remaining positions in chronological order | 6.629 | 10 |
| Identify every bit of the clock | 8.911 | 10 |

The gain over a good planned order is small. Most of the saving comes
from asking what will settle the choice. [Costs](ideal.json) ·
[Explicit family check](cost_check.json)

## Reproduce

With NumPy, Python and Lean 4.35.0 available, run these commands
here. The optional second compiler invocation uses FormalGen with
a writable managed disk Scratch directory in `TMPDIR`.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_cadence.py check
python3 -B run_cadence.py check --formalgen
```

## Next step

Change the prior, the hit law or the price while keeping the ring
fixed. Test which local patterns still force a revisit. The observer
here is given the family, channel and loss. Discovering a useful
control rule without those inputs remains open.

carrier: catalytic_tape
geometry: cyclic high sets and the positions reachable at a chosen cadence
tape-native loop: borrow, disturb by pi shifts, extract paid histories, uncompute and verify
repro: python3 -B run_cadence.py check
hardware dependency: none
