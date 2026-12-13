# When phase carries the evidence

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel

**In this sensor, every untagged reply is equally likely under every
translation. A reader with the relative clock made 155 correct moves
in 177 previously disputed cases. Erasing the tag reduced that to zero.**

A one-to-one renaming of the same tags also reduced the cyclic
reader's count to zero. No information was lost in that operation.
A second reader that learned which four tags belonged together
made **149** correct moves with either naming. This distinguishes
the useful relationship in the observations from the coordinates
the reader expects.

[Initial protocol](PROTOCOL.md) at `39ef349e` ·
[First scores](summary.json) and [follow-up protocol](RESERVE.md)
at `d2ea0480` · [Held-out scores](heldout.json) ·
[Risk argument](RISK.md) · [Proofs](Trust.lean)

## Where the information lives

The [previous study](../noisy_calibration/README.md) translated a
sender's memory into a receiver's vocabulary on a three-bit cube.
Two trusted matches and a marked local star leave 151,200 possible
translations. Observing one edge and then another through the same
card can reveal whether they share an endpoint. The earlier reader
allowed one bad answer. This time there is **no cap on errors**.

The new sensor is constructed. Each round it gives a uniformly random
first symbol and a position on an eleven-position clock. The reader
pays for one partner. Four of the eleven possible partners share an
endpoint with the first symbol and seven do not. The table gives the
probability of each individual partner.

| Tag relative to a hidden origin | Each neighbor | Each disjoint partner |
|---|---:|---:|
| Four consecutive positions | 15/67 | 1/67 |
| Remaining seven positions | 1/67 | 9/67 |
| Position erased | 1/11 | 1/11 |

For an adjacent pair the eleven rows contribute 4 × 15 + 7 × 1 = 67
tickets. A disjoint pair gets 4 × 1 + 7 × 9 = 67 too. Each position
is drawn independently and uniformly. Without the tag, a record of
n replies has probability 11 to the power −n for **every** dictionary,
conditional on the first tokens. More data from this channel alone
cannot distinguish them.

With the tag, a pair attains probability 15/67 somewhere exactly
when its two symbols are neighbors. A complete conditional law
therefore identifies adjacency without knowing the phase origin.
The earlier [incidence census](../noisy_calibration/certificates.json)
distinguishes every map with the two supplied matches. The present
reader receives finite samples. It sees positions relative to the
first observation and never sees the correct origin.

This clock is an extra measurement on calibration probes. It is
separate from the [relative phase changes](../phase_transfer/README.md)
used to generate the sender's message. We imposed the channel's
dependence on phase. We did not discover a physical oscillator or
infer an unobserved clock from independent uniform readings.

## The filter

A translation predicts how to divide possible replies into two groups.
Assume the true map stays fixed and replies are uniform **within**
each of its groups. The chance of picking either group may vary with
time, tag and history. Every 32 rounds the reader fits a chart and
origin from at most 64 past probes. The fitted chart supplies proposed
weights for the next block. It cannot settle a move on its own.

For each candidate map separately, measure whether the proposal keeps
predicting extra detail inside that candidate's groups. If the map
is right, every member of the realized group was equally likely.
A steady advantage inside the group is evidence against the candidate.
Keep the family of maps that have survived the test so far. Release
the move, the offered-symbol forecast and the full map separately,
each at first unanimous agreement on a nonempty family.

A single account starts after the first 32 probes and challenges a
map when its evidence factor reaches 100. The **reserve** version
divides its risk allowance equally across five possible starts and
requires a factor of 500 from any one start. Late accounts let the
reader recover from an early bad predictor. All five see the same
subsequent probes. There is no additional sampling.

For either preselected rule the probability of **any wrong release
on one run** is at most 1% under the stated condition, for each
fixed true map, even when checking after every reply. This covers
all three outputs together. It is a per-run bound, not a statement
that 99% of the responses among answered cases must be correct.
[Derivation and assumptions](RISK.md)

## New histories and a moving clock

The held-out test used 240 new histories from the original 70-box
game, 60 each at lengths 4, 10, 16 and 18. The receiver already
knew to wait in 63 cases. The remaining 177 required calibration
and had strict optimal actions. Both rules had the same 192 paid
probes, the same predictive fits and the same simulated outcomes.

| Sensor and predictor | One start, correct moves | Five starts, correct moves | Five starts, deferred | Correct before full map | Forecast gain in bits per probe |
|---|---:|---:|---:|---:|---:|
| Stable clock, cyclic fit | 101 | 155 | 22 | 127 | +0.373 |
| Scrambled tags, cyclic fit | 0 | 0 | 177 | 0 | −0.796 |
| Shifted clock, cyclic fit | 16 | 89 | 88 | 83 | −0.076 |
| Renamed tags, cyclic fit | 0 | 0 | 177 | 0 | −0.765 |
| Original or renamed tags, learned grouping | 68 | 149 | 28 | 121 | +0.280 |

There were **zero wrong moves** with either rule. The five-start
reader made one wrong full-map identification after a shift. In
[case 213](heldout.jsonl#L214) the true map was 115993. At probe
150 all six remaining maps correctly recommended waiting and agreed
on the offered-symbol forecast. At probe 186 the true map was
excluded and the reader incorrectly declared map 85879. The
one-start reader with learned grouping also made one wrong forecast
and map, on case 191. That family became empty three probes later.
No errors are hidden by subsequent abstentions.

The shift time was drawn from 48, 64 and 80. The displacement was
uniform on 1 through 10. The reserve reader acquired 75 correct
shifted moves it had missed with one start, losing two previously
correct releases. It improved in all three timing groups, from 3 to
30, 8 to 36 and 5 to 23. With a stable clock it gained 56 and lost
two. Mean cost to move, including 192 for each abstention, was
129.1 probes with a stable clock and 179.4 after a shift for the
reserve reader. It can still fail to recover within budget.

Forecast gain measures the log probability assigned to the **next
calibration reply** before seeing it, relative to guessing uniformly,
averaged over the 160 probes after warm-up. It is separate from
the game forecast about the offered symbol. In shifted cases the
last block gained 0.496 bits per probe despite the negative overall
average. The starts protect useful late predictions from early losses.

The recoding multiplies each relative position by three modulo eleven.
Multiplication by four inverts it. The cyclic fit expects adjacent
tags in unit steps. The flexible fit considers every four-element
subset of the eleven tags. For each map it selects the four largest
ratios of the two mode likelihoods. Numbering labels on first
appearance makes the ordered inputs exactly identical under any
fixed bijective rename. This equality was checked on all 240 paired
streams. The flexible reader still receives a tag and knows the
number of high positions and the two candidate weight patterns.

Counting the 63 immediate waits, the reserve reader answered 218 of
240 stable cases, 152 after a shift and 212 under learned grouping.
The sender's separate registration cost 22,487 incidence pairs in
total. The clocked message occupied two or three bytes and relied on
the shared 264,954,282-byte policy arrays. Each calibration probe
charges one primary and one paid partner. No change in the original
game's terminal performance is claimed.

## Why the first rule needed a follow-up

The first panel reused 240 known packets with fresh calibration
streams. Here are its **173 disputed cases**. The original clock
shifted five positions after probe 64 in the shift arm. A conventional
comparison fits a stationary model with a uniform prior on the
translation and origin. It weights translations by the chance of
the observed game offer given the message. Every 32 rounds it stops
if the posterior on one move reaches 99%. The fixed 96-round
comparison forces the move of the best joint map and origin.

| Sensor | Conditional test, right / wrong / deferred | Stationary posterior, right / wrong / deferred | Forced at 96, errors |
|---|---:|---:|---:|
| Stable | 112 / 0 / 61 | 173 / 0 / 0 | 0 |
| Scrambled | 0 / 0 / 173 | 79 / 35 / 59 | 61 |
| Shifted | 11 / 0 / 162 | 155 / 10 / 8 | 55 |

With the right model the posterior was both fast and accurate,
averaging 67.9 probes versus 145.4 for the conditional test. In 1,
68 and 135 disputed cases respectively, later evidence withdrew
the first posterior commitment at least once. In 0, 3 and 23
respectively it reached the opposite commitment. The evaluation
kept the first release. [All checkpoint totals](summary.json)
include the other fixed budgets and the round-zero prior.

The one-start filter's only wrong outputs in the full original
panel were a forecast and map in [stable case 184](streams.jsonl#L185),
where the move was already known. The true map left the family
2, 5 and 3 times out of 240 in the three arms. These are finite
sample counts. A probability bound is not a cap on an observed
error fraction.

## When more readings cannot help

For 92 of the first 240 cases there is another allowed chart with
the same physical offered edge and a strictly opposite best action.
Suppose that chart is true, while the sensor consistently reports
the original chart. The entire calibration record is identical
to an honest run with the original chart. The conditional filter
then gave 59 wrong moves and 33 abstentions. The posterior rule
gave 92 wrong moves. This paired counterfactual deliberately
violates the within-group assumption. No reader of this record
alone can be correct with certainty in both worlds. [Witnesses](misreport.json)

## Verification

[Lean and FormalGen](proofs.json) checked 13 statements. The
[proof notes](RISK.md) specify the mathematical inputs and what
remains in Python. The [numerical audit](audit.json) used literal
endpoints and separate exact products for all 3,120 true-map
account comparisons. No rounded exclusion time differed. Python
also supplies the policy, likelihood optimization, simulated
schedules, action comparisons and direct enumeration. All results
are for this finite construction.

Run from here using Python, NumPy and Lean 4.35.0. The full replay
regenerates both panels in memory and compares every record. The
optional second kernel call needs a writable managed disk TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_confidence.py check
python3 -B run_confidence.py replay --formalgen
```

## Next step

Remove the tag itself. Independent uniform positions make recovery
impossible here. Give the hidden clock temporal persistence while
preserving the same uninformative one-reading distribution. Can a
reader infer useful phase from the sequence, and lose it again when
the order is shuffled? Compare matched histories and retain the
within-group safety check.

carrier: catalytic_tape
geometry: dictionaries partition each next reply into four neighbors and seven other symbols
tape-native loop: borrow sign bits, apply pi shifts, extract phase and readings, undo and verify
repro: python3 -B run_confidence.py check
hardware dependency: none
