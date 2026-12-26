# Can the Compass find a causal connection without replay?

**Yes, if it can vary the commands privately and observe the task.**
In the drifting worlds, every command produces an even split of signs
in the population at any single time. The order of the signs carries
information. After identifying a connection, the Compass predicted
whether the sign would change on 72.40% of fresh pairs. Always
predicting no change got 50.34% on those pairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fresh.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What the observer can learn

Imagine turning on one switch between two readings. If it reaches the
output, that output tends to flip. If it misses, the output tends to
repeat. Either sign still has probability one half at either time.
For three switches the question becomes which subset of them matters.
Two active switches reaching the same register cancel each other.

The [protocol](PROTOCOL.md) was committed as `75ef1078` before
measurement. We crossed all 203 partitions of six handles with the
eight possible subsets, including no connected switches. All 1,624
simulated worlds passed the earlier training and handle selection.
After 6,000 honest episodes, the observer uses the first handle where
two forecasts disagree. This test identifies routes at that handle.

[Independent routes](../../instruments/independent_routes/README.md) could interrogate
one frozen event repeatedly. [Here](fresh_world.py) the starting input
can recur, but every reading uses a new four-step future. We restore
the borrowed control registers after each reading. The observer sees
one three-bit command and one sign per tick.

Write k for the true subset, x for a command and b for the sign that
would have appeared without the command. For each proposed subset h
the [observer](observer_fresh.py) undoes the effect h predicts.

    measured sign y = b XOR parity(k AND x)
    residual z(h)   = y XOR parity(h AND x)

For the right subset the residual is b. For every wrong subset,
exactly four of the eight commands reverse b. Drawing x uniformly,
independently of the past and current untreated sign, turns each
wrong subset's residual sequence into independent fair bits. The
right subset can stand out if it leaves some predictability behind.

The observer tests two patterns. One score favors a consistent sign
of either orientation. The other favors consecutive signs repeating.
The primary rule averages the scores and accepts only a unique first
threshold hit at 800. A tie or spent budget leaves the question open.
The two patterns and the parity response family were supplied in
advance. The learner infers the subset.

## Results across all 1,624 worlds per row

A reading costs one unit plus one per switch turned on. The observer
reserves four units before drawing a command. Mean cost includes
withheld decisions. Mean readings is among issued decisions. The
larger budgets extend the same streams.

| Condition | Budget | Right | Wrong | Withheld | Empty | Nonempty | Mean cost | Mean readings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steady | 128 | 1,499 | 2 | 123 | 195 | 1,306 | 71.92 | 27.06 |
| Steady | 256 | 1,621 | 2 | 1 | 202 | 1,421 | 74.34 | 29.72 |
| Steady | 512 | 1,622 | 2 | 0 | 202 | 1,422 | 74.34 | 29.77 |
| Drifting | 128 | 871 | 5 | 748 | 117 | 759 | 98.55 | 30.14 |
| Drifting | 256 | 1,349 | 7 | 268 | 170 | 1,186 | 135.75 | 44.96 |
| Drifting | 512 | 1,579 | 7 | 38 | 194 | 1,392 | 154.76 | 58.51 |

Empty means an affirmative decision that no switch reaches the output.
Empty and nonempty together count all issued decisions, including
errors. At 128, error among decisions was 2/1,501 steady and 5/876
drifting. The old seven-command decoder cost 16 and always answered.
It made 436 and 667 errors respectively with new futures.

In steady worlds the orientation stays fixed. At 128 the consistent
sign score alone got 1,534 right. In drifting worlds the orientation
starts fair and flips with probability 1/16 per step. At 256 the
combined rule got **668 more** right than the consistent sign score
alone (1,349 versus 681). The repeat score alone got 1,356 right.
Combining the two protects against uncertainty about which pattern
will be useful. Each component can win in its preferred setting.

## Prediction after the decision

Freeze the decisions at 128. Before seeing either outcome, predict a
change if the new commands differ in parity on the chosen subset.
Score 32 disjoint pairs per world on separate streams. The table
includes every nonempty call, even incorrect ones.

| Condition | Selected worlds | Correct / pairs | Accuracy | Always same | Evaluation cost |
|---|---:|---:|---:|---:|---:|
| Steady | 1,306 | 31,548 / 41,792 | 75.49% | 50.11% | 209,581 |
| Drifting | 759 | 17,585 / 24,288 | 72.40% | 50.34% | 121,452 |

Pairs are nested within selected worlds. The full evaluation across
all worlds cost 260,359 and 259,635 units respectively, separate
from learning. [Results](results.json) also reports all issued calls
and the breakdown by true subset.

For a correct subset, the four independent steps per event each
have a 0.04 flip probability on this axis. The chance of matching
the predicted change is (1 + 0.92^8)/2 in steady worlds. A drifting
orientation multiplies the correlation by 1 - 2/16, giving 72.45%.
This calculation explains how much predictability survives the noise.

## What order contributes

The [order check](temporal.py) was added **after** the registered run.
Fix the first 96 readings and keep each command with its outcome.
Count worlds where the true subset's score reaches at least 800 at
that exact point. Then compute the expected count over every possible
ordering by counting binary runs conditional on the two sign totals.

| Condition | Repeat rate | Repeat score in order | Expected after permutation | Consistent sign score either way |
|---|---:|---:|---:|---:|
| Steady | 75.59% | 1,374 | 1,369.30 | 1,620 |
| Drifting | 72.77% | 1,132 | 38.15 | 109 |
| Independent fair signs | 49.93% | 0 | 0.06 | 0 |

The drifting signal largely disappears when order is lost. This
[diagnostic](temporal.json) uses the true subset, ignores competing
subsets and has no early stopping. It measures where the evidence
comes from. The decisions above remain the performance test.

## When the observer should stay uncertain

- **Independent fair signs.** Replace the drifting orientation with
  a new fair bit each time. Every subset then gives the same law of
  observations. The rule withheld in 1,616 worlds at 128. Of eight
  answers, one happened to be correct.
- **Time masquerading as control.** A disconnected task reversed
  its sign on a clock. Cycling commands in a fixed order gave 1,508
  false claims of contact at 128. Private random commands gave 11
  false claims and 1,613 abstentions. With a steady disconnected
  task the rule correctly reported an empty subset 1,516 times,
  made five false claims and withheld 103 times.
- **A working display on the wrong target.** The switches controlled
  a decoy while the task stayed disconnected. Trusting that display
  gave 1,510 false claims of task contact at 128. For every trace we
  constructed a twin in which the display really was the task and
  checked that the readings matched exactly. If arbitrary redirection
  is allowed, the observer keeps all task subsets possible.

Private randomization protects against the clock. The decoy responds
to the private command itself. Certifying the target requires some
additional observation that distinguishes those two worlds.

## Proof and reproduction

[Lean](Fresh.lean) checks cancellation, balance under wrong subsets,
pair and fair-sign identities, a count of threshold hits on finite
binary trees and the obstruction from identical displays. For one
wrong subset, at most 1/800 of fair paths hit the combined threshold
by any fixed finite horizon. Adding the seven bounds gives **at most
7/800 (0.875%) probability of a wrong decision per run** under the
specified parity model and private uniform commands. This includes
runs that abstain. With independent fair signs all eight subsets have
the fair law and any decision has probability at most 8/800.

These bounds concern the measured output. They assume stable wiring,
an untreated sign independent of the current random draw conditional
on the past, and the specified intervention. The proof does not
certify the Python implementation or the physical identity of the
receiver. The simulation uses seeded pseudorandom draws.

The [verifier](verify.py) checks 11 theorem dependencies, replays the
full panel and checks the two linked FormalGen receipts for
[balance](evidence_balanced.json) and [thresholds](evidence_crossing.json).
[Records](records.jsonl) contain one row per world. Each hexadecimal
digit stores a reading with the outcome in its high bit and the
command in its low three bits, earliest first. The full panels include
unused prefixes and continuations for comparing policies. The evaluator
checked 415,744 sensor rows and restoration across 6,051,024 readings
and 9,074,198 temporary toggles. Each policy pays only for what it reads.

Run here with NumPy 2.3.5, Lean 4.35.0 on PATH, Lab FormalGen and
managed disk scratch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_fresh
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the observer discover which time separation carries evidence?
Interleave independent drifting signs so adjacent readings reveal
nothing while readings two steps apart retain memory. Hide the lag,
charge all candidate lags against one error budget and keep the clock,
independent fair signs and redirected receiver as controls.

carrier: catalytic_tape
geometry: surviving switch subsets under randomized interventions on fresh events
tape-native loop: borrow, toggle, read once, uncompute, restore, verify and predict
repro: python3 -B verify.py
hardware dependency: none
