# The clock hidden in the order of observations

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes

**Every reading alone was uniform. From the order of 96 readings
the Compass recovered the period in 227 of 240 trials.** It used
its frozen predictions for the next 96 to settle 153 of 177 disputed
moves correctly. It deferred on 24. Shuffling the same observations
left every disputed move unresolved.

The strongest distinction is between **recovering the relationship**
and **knowing how it will play out**. In this construction, exact
probabilities at pairs of times reveal the clock length and the map
between observers. Two clocks can agree on all those probabilities
and still call for opposite predictions after the very same history.
[Why a third time matters](RECONSTRUCTION.md)

[Protocol](PROTOCOL.md) committed at `e16e8401` ·
[Scores](comparison.json) · [All records](observations.jsonl) ·
[Exact census](moments.json) · [Checks](proofs.json)

## What the observer gets

In the [original game](../frequency_memory/README.md) a hidden box
contains four distinct three-bit cards. Draw with replacement, hide
one random bit and show the other two. Each reading identifies a
cube edge. The target asks if the three neighbors of a marked corner
are in the box. At transfer the receiver must decide whether to spend
its one purchase now or wait, under the fixed 20-draw policy.

This test reuses the [240 messages](../phase_confidence/fresh.json)
from the second panel of the previous experiment. The new evidence
consists of fresh simulated calibration streams. The sender and
receiver use private names for the edges. They share two trusted
matches, the cube model and the game clock. The receiver knows the
unordered three local symbols at its target. There are still
151,200 possible translations. In 63 cases all of them already
recommend waiting, leaving 177 disputed transfers.

The **calibration clock** is separate. Its tags, period, phase and
binary pattern are hidden. The reader knows the two response
distributions and can count arrivals. Exactly one tick passes per
observation. Each time the reader sees a uniform first symbol u and
pays for a different partner v. Only (u,v) leaves the simulator.

| Mode | Each of four neighboring edges | Each of seven disjoint edges |
|---|---:|---:|
| High | 15/67 | 1/67 |
| Low | 1/67 | 9/67 |

The generator draws a primitive binary cycle with a high fraction
of 4/11, starts at a uniform position and advances by one per
reading. It assigns 80 cases each to lengths 11, 22 and 33. For a
single reading, both kinds of partner have probability 1/11.
The [previous study](../phase_confidence/README.md) chose each
position independently. Erasing its tags erased all evidence. Here
the unknown position persists and moves predictably.

## Blind forecasting and action

[The learner](blind.py) sees just 96 ordered pairs. It searches
all periods 1 through 40, all translations and all binary patterns
at each period. It knows neither the generator's three periods nor
the high fraction. For each residue and map count adjacent replies
h and disjoint replies m. The better of 16h and 13m selects high
or low, with ties going to low. Sum those scores and subtract four
per position. The scores approximate quarter bits of log likelihood.
Ties favor shorter periods, then smaller map indices. Independent
choices at each residue make this search exact for that score.

Freeze the winning chart and pattern. For the next 96 replies score
the forecast issued from the first symbol and the arrival index.
Log gain means bits per partner over the uniform 1/11 prediction.
The **game forecast** is separate. It gives the two numerators for
one or two repetitions of the offered symbol under the game model.

The fitted translation supplies predictions only. All 151,200 maps
start the test with equal standing. For each surviving map partition
the possible partners into its neighbors and disjoint edges. Multiply
its evidence account by the forecast weight of the observed reply
divided by the average forecast weight in its group. Eliminate the
map if the conservative product reaches 100. Release a move, a game
forecast and a complete map separately, each at the first nonempty
unanimous agreement among surviving translations.

Under a fixed true map with replies conditionally uniform within each
true group, each exact factor for that map averages one given the
past, first symbol and group. The [one-account argument](../phase_confidence/RISK.md)
bounds the probability of any wrong release in one run at 1%.
The bound covers the outputs jointly for a rule selected in advance.
The actual error fraction among answered cases can differ. The
implementation rounds each log factor down in units of 1/4096 bit
and uses threshold 27,214. It can defer indefinitely. This is a
statistical test, so eliminated maps can still be logically possible.

## Results

Each row below uses the **177 disputed cases**, with 96 future
forecasts per case and the same total probe budget. The transfer
criterion in the protocol passed.

| Order | Bits per partner | Correct moves | Wrong | Deferred | Correct with multiple maps left |
|---|---:|---:|---:|---:|---:|
| Forward | +0.462 | 153 | 0 | 24 | 132 |
| Reversed | +0.468 | 151 | 0 | 26 | 129 |
| Same pairs shuffled | −0.815 | 0 | 0 | 177 | 0 |
| Independent positions | −0.832 | 0 | 0 | 177 | 0 |

The reversal reads the whole paid record backwards, fitting anew
on the original last 96 pairs in reverse. It preserves a cycle in the
opposite direction. The shuffle also keeps every pair intact but
destroys their reliable timing. Its counts can still carry finite
sample clues. Independent positions give the exact zero-information
control. The two negative gains measure the cost of forcing a
periodic predictor on those controls. These are paired comparisons.

For the forward reader, 43 early decisions were purchases. It made
**26 correct disputed moves with an imperfect inferred clock**.
Including deferrals at the full budget, the mean cost to a disputed
move was 151.7 probes. The game forecast was correct 148 times and
unreleased 29 times. The full dictionary was correct 131 times,
wrong once and unreleased 45 times.

| Forward period | Correct length / 80 | Exact aligned pattern / 80 | Correct fitted map / 80 | Future modes right | Correct disputed moves |
|---|---:|---:|---:|---:|---:|
| 11 | 78 | 78 | 76 | 99.21% | 61 / 63 |
| 22 | 78 | 59 | 75 | 97.76% | 51 / 58 |
| 33 | 71 | 32 | 68 | 92.14% | 41 / 56 |

Across the 240 forward streams the fitted program was exactly right
169 times, including 167 with the correct fitted map. It predicted
22,203 of 23,040 future modes and gained 0.444 bits per partner.
The reversed reader recovered 231 lengths and 164 complete patterns.
Counting immediate waits, forward made 216 correct moves and reverse
214. Both controls made just the 63 immediate moves. The full
[breakdowns](comparison.json) include timings and each period.

**One wrong full map.** In [case 42](observations.jsonl#L43)
the pattern was perfect. Six remaining maps agreed to wait at
probe 149. Four agreed on the game forecast at 152. At 171 only
maps 28128 and 28142 remained. They exchanged local symbols 6 and
8 but both sent the offered symbol 4 to edge 3. At 172 the true
map 28128 was excluded. The reader released 28142. The
[independent trace](audit.json) reproduces every elimination time
on that stream. The true map was excluded twice in forward and twice
in shuffled, never in reverse or independent. All other outputs
were correct when issued.

## Where pairwise information ends

Under a uniform initial position the first positive peak of the
probability of an exact repeated pair gives the primitive period.
The full two-time distribution at this lag recovers adjacency and
hence the translation given the anchors. The pattern itself can
remain ambiguous. We counted all primitive binary patterns with
4/11 high positions, identifying rotations.

| Length | Patterns up to rotation | Distinct two-time signatures | Distinct through three times |
|---|---:|---:|---:|
| 11 | 30 | 20 | 30 |
| 22 | 14,520 | 6,810 | 14,520 |

A second implementation using gaps between highs reproduced the
counts. Of 9,660 unordered pairs of distinct 22-position patterns
with identical two-time laws, 2,560 pairs differ even after allowing
reflection. In [one such example](RECONSTRUCTION.md#the-same-history-can-call-for-opposite-predictions)
two identical earlier replies put the next repeat probability at
7.90% under one rhythm and 15.86% under the other.

A subsequent [proof](RECONSTRUCTION.md#why-order-three-suffices-including-length-33)
also covers all 10,752,030 primitive rotation classes at length 33.
These are exact distributions over random starting positions. The
finite learner fits a full program directly. It never receives a
table of exact probabilities. The results rely on the supplied
geometry, noisy sensor law and regular sampling. They do not
establish a universal clock, a preferred arrow of time, or an
improvement in the terminal score of the original game.

## Reproduction and cost

Each case uses a two- or three-byte message and a shared
264,954,282-byte policy atlas. Sender registration already used
22,487 incidence pairs across the panel. Each of the 192 new
calibration probes charges a first symbol and one partner. We
generated the entire record even after a move to check later
outputs. [The generator](untagged.py) borrows a dirty tape, extracts
the paid pairs and verifies byte-for-byte restoration by SHA-256.
The fitting and verification work is additional.

Run here with Python, NumPy and Lean 4.35.0. The second kernel call
via FormalGen needs a managed disk-backed TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_hidden.py check
python3 -B run_hidden.py replay --formalgen
```

The replay compares all 960 records byte for byte. The shorter check
recreates both censuses, all summaries, 960 true-map histories by
direct integer products, a detailed error trace and 12 tests. No
true exclusion time differed between exact and rounded products.
[Lean](Hidden.lean) and [FormalGen](proofs.json) check 15 statements. The
[proof boundary](RECONSTRUCTION.md#verification-boundary) separates
these from the written argument and Python results.

## Next step

Remove the guarantee of one reading per tick. Can the observer
recognize a missed tick, regain alignment and decide when it is
still safe to transfer a move? Hold the number of paid readings
fixed and compare hidden gaps to the same gaps disclosed.

carrier: catalytic_tape
geometry: an unknown cyclic binary word and a family of 151200 incidence maps
tape-native loop: borrow, disturb by pi shifts, extract paid pairs, undo and verify
repro: python3 -B run_hidden.py check
hardware dependency: none
