# When should the Compass challenge its memory?

**One question before the old rule can take over is a useful time to
challenge it.** In 64 fresh streams with two stable replacements, switching
after four matches cut false uses from 69 to 33 relative to waiting for
five. Forecast error also fell. A threshold fitted on earlier streams
chose three and met the same [registered criteria](PROTOCOL.md).

The simpler control matters. Asking random questions until four matches
and then challenging produced **18 false uses** and nearly identical
forecast error to splitting until four. This run supports timing a
challenge. It leaves the benefit of deliberate exploration uncertain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B inquiry.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

![Two readers in stream 1710 and the measured tradeoff across eight query policies](timing.png)

## A question with consequences

At panel 80 in stream 1710 the two readers had made exactly the same
purchases. Their stored rule 74 had matched four answers in a row.
Their live trackers already assigned at least 80% mass to the correct
replacement, rule 72. Four translations fit the five most recent pairs.

| Choice | Stored 74 | Rival 51 | Rival 53 | Rival 67 | True 72 | Paid answer | New streak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split at site 12 | 0 | 0 | 1 | 1 | 0 | 0 | 5 |
| Challenge at site 5 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

Both readers bought one sign. Both received zero. At site 12 that answer
confirms memory, which then overrides the live prediction and gets eight
of the next 16 signs wrong. At site 5 it contradicts memory, so the live
tracker keeps making predictions. Each row is an observed trajectory.

[Lean](Timing.lean) checks the compatible set, cyclic search, fifth match,
reset and next-panel disagreement. For any positive activation threshold,
it also proves that the only inactive streak from which a single hit
can activate memory is exactly one below threshold. This fact follows
from the update rule. Whether challenging at that point helps in a
particular world is an empirical question.

## Design and fitting

We [registered the protocol](PROTOCOL.md) at `20453f6c` and froze the
[training table](training.json) at `48ac51c0` before generating test data.
The [previous run](../challenge_memory/README.md) found that constant
challenge can slow learning. We supplied two ways to spend the same one
answer after standby. Split divides the rules consistent with the last
five purchases as evenly as possible. Challenge maximizes the number of
those rules that contradict memory. Each reader retains the old identity
separately from the live tracker. Five consecutive paid matches put
memory in charge of the next prediction. Any miss resets the count.

The [fitter](train_timing.py) replayed seven thresholds on the old
measurement bank, streams 1500 through 1563. Each candidate received only
its own purchased answers. The offline scorer used the archived random
answer, unavailable to the candidate unless it bought that site, to score
predictions made before purchase. Training included all 20,480 forecast
steps per threshold, counting shared prefixes in each branch. No change
times or target labels entered the selection rule.

| Start challenging after | Ordinary mean squared error | Error counting archive predictions twice |
| --- | ---: | ---: |
| 0 matches | 0.167779 | 0.172759 |
| 1 match | 0.165164 | 0.170096 |
| 2 matches | **0.163856** | 0.169374 |
| 3 matches | 0.164097 | **0.168980** |
| 4 matches | 0.164768 | 0.170334 |
| 5 matches | 0.166438 | 0.173518 |
| Never | 0.166547 | 0.174848 |

The registered extra cost selected three matches. The ordinary optimum
of two is a sensitivity check on training data only. The fitted reader
learned one threshold from a supplied menu. It was given the observable
streak, the two objectives, the five-match activation rule and the family
of 96 signed translations.

## Held-out results

Fresh streams 1700 through 1763 each begin with reference A and then
translation B. A period of scrambling follows. At an unannounced fork,
B returns, its shift changes, its source face changes, or scrambling
continues. All readers see the same public panel and freeze their 16
forecasts and one site before seeing their own answer. The main results
below pool 1,930 forecasts in each of the two stable replacement worlds.
Each use of memory in either world counts once, including consecutive uses.
Lower Brier error is better. The last column scores only sites unpurchased
by **every** policy on that panel, 50,136 signs across both conditions.

| Policy | Challenges | False uses | First five forecasts | Later forecasts | Brier error | Unpurchased error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always random | 0 | 92 | 24 | 68 | 0.09938 | 0.09875 |
| Always split | 0 | 96 | 23 | 73 | 0.09816 | 0.09754 |
| Random mix | 804 | 69 | 25 | 44 | 0.09588 | 0.09622 |
| Wait until five | 69 | 69 | 19 | 50 | 0.09681 | 0.09637 |
| Split until four | 143 | 33 | 27 | 6 | 0.09120 | 0.09162 |
| Fitted, split until three | 305 | 33 | 30 | 3 | **0.08950** | **0.08972** |
| Random until four | 125 | 18 | 11 | 7 | 0.09121 | 0.09142 |
| Always challenge | 3,860 | **17** | 16 | 1 | 0.10168 | 0.10285 |

The first-five and later columns divide the false uses by the number
of new answers already available. Each policy returns to its fallback
after a miss. Of the 143 four-match challenges, 119 chose a different
site from the split proposal. For the fitted rule this was 257 of 305.
The random mix used the training rate of 2,299 challenges per 12,440
standby panels. Its realized frequency in these replacement worlds was
much higher than the four-match rule's. The mix controls for ignoring the
streak, with no guarantee of equal challenge counts in each test world.

### Registered comparisons

Both the designed and fitted switches met the three criteria separately.
The [complete results](results.json) include per-stream scores, all timing
counts, differences from each comparator, and the pre-fork gap.

| World and policy | False uses | Affected streams | Error | Live forecasts at 80% on replacement | Median answers to 80% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shift, split | 44 | 26 | 0.09685 | 1,159 | 12 |
| Shift, challenge | 11 | 5 | 0.10547 | 981 | 14 |
| Shift, switch at four | 16 | 10 | 0.09149 | 1,153 | 12 |
| Shift, fitted at three | 16 | 11 | 0.09023 | 1,143 | 12 |
| Face, split | 52 | 30 | 0.09947 | 1,160 | 13 |
| Face, challenge | 6 | 4 | 0.09789 | 1,036 | 14 |
| Face, switch at four | 17 | 10 | 0.09090 | 1,152 | 13 |
| Face, fitted at three | 17 | 9 | 0.08878 | 1,151 | 13 |

- **Memory protection.** Both switches kept at least half the reduction
  in false uses from split to constant challenge in each world. Versus
  split the four-match switch improved 19 streams and worsened three
  on the changed shift, then improved 27 and worsened three on the
  changed face. For the fitted policy the counts were 19 and three,
  then 28 and seven.
- **Replacement learning.** Versus constant challenge, the four-match
  switch lowered forecast error in 41 of 64 and 40 of 64 streams.
  The fitted switch did so in 42 of 64 in both conditions. Both
  increased the number of forecasts where the live tracker assigned at
  least 80% mass to the replacement and beat split on pooled error.
  Every stream reached 80% in both worlds for all eight policies.
- **Returns and shuffle.** Prompt recall requires an inactive slot
  containing B and first correct use after one to five returning purchases.
  Both switches stayed within the specified return and shuffle tolerances.
  Both had more false uses than uniform sampling on continued shuffle.
  Their first-ten return errors also rose slightly.

| Policy | Prompt returns out of 64 | First-ten return error | Shuffle uses out of 1,930 | Shuffle error | Gap uses out of 1,589 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 61 | 0.09520 | 82 | 0.27240 | 27 |
| Split until four | 62 | 0.09985 | 92 | 0.27036 | 32 |
| Fitted at three | 61 | 0.09984 | 97 | 0.27236 | 46 |
| Random until four | 63 | 0.09863 | 85 | 0.27198 | 35 |

### Holding the history fixed

On split histories with exactly four matches, we scored both proposed
sites against the hidden panel. Only the split answer updated the reader.
With a stable replacement the challenge site exposed a contradiction in
**102 of 119** opportunities and split did so in **57 of 119**. Challenge
alone caught 51 and split alone caught six. On true returns neither
contradicted B in 60 opportunities. On continuous shuffle the counts were
38 and 36 of 80. The advantage depends on a persistent alternative.

### Exploratory sensitivity

The [follow-up](sensitivity.json) resampled the 64 stream IDs with
replacement 20,000 times, keeping the two worlds, all panels and all
policies together. The middle 95% of pooled Brier differences for
switching at four versus waiting for five ranged from -0.00812 to
-0.00308. Against random until four it ranged from -0.00301 to +0.00301.
Fitted versus random until four ranged from -0.00505 to +0.00144.
The lowest measured error therefore gives limited evidence for choosing
three over the simpler control. These descriptive intervals are
conditional on the templates, training fit and worlds tested.

Another diagnostic asks how often false reuse overruled a live tracker
already at 80% or higher on the correct replacement. This occurred in
53 of 96 false uses under split, 35 of 69 under wait, two of 33 under
the four-match switch, and zero of 33 under the fitted switch. Most
remaining errors for those switches came in the first five forecasts.
The archive can act on a streak before the new evidence has accumulated.

## Verification and reproduction

The [tape](tape.json) contains 6,144 measured panels, 201,326,592 shared
reads, 24,576 phase rows and zero incorrect or ambiguous votes. All
borrowed state was restored. Each path costs 96 panels times 49 signs
times 256 conditional restarts, or 1,204,224 restarts. Calibration,
planning and offline evaluation are separate from this per-path budget.

The [blind replay](redacted.py) consumes only public words, uniform
starting sites, independent coins and the [paid pairs](observations.jsonl).
[Action rows](actions.jsonl) follow the four worlds above, then the
eight policies in [blind.json](blind.json), with the same twelve fields
as the [previous run](../challenge_memory/README.md). The [independent
audit](audit.json) rebuilt 163,840 query decisions and 327,680 forecast
vectors including live comparators, and checked 48 score groups.
Two FormalGen receipts link the [activation boundary](evidence_boundary.json)
and the [measured example](evidence_choices.json). The nine Lean statements
cover finite properties and this example. Transfer performance is empirical.

Run here with managed disk scratch, Python 3.14, NumPy 2.3.5, Lean 4.35.0
and Matplotlib 3.11.2 for the optional plot.

```sh
python3 -B train_timing.py
python3 -B fresh_tape.py
python3 -B buy.py
python3 -B inquiry.py --check
python3 -B sensitivity.py
python3 -B -m unittest -v test_timing
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
MPLCONFIGDIR="$TMPDIR/matplotlib" python3 -B plot_timing.py
```

## Next step

Move the activation threshold away from five. Compare a switch fixed at
four with one that challenges one answer before activation, using both
uniform and split fallbacks. Can an observer trained across several
thresholds learn that relative timing and transfer it to an unseen one?

carrier: catalytic_tape
geometry: conditional choice between a balanced partition and a challenge to memory
tape-native loop: borrow, compare, restore, forecast, time one question and revise
repro: python3 -B verify.py
hardware dependency: none
