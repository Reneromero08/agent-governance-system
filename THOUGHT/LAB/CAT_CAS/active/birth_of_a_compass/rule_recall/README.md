# Can a geometry return before the evidence identifies it again?

**Yes in 58 of 64 streams under the registered definition.** The
Compass used an old rule to predict all 16 signs of a new panel
correctly while at least two rules still fit every answer since the
return. Its live tracker assigned the remembered rule a median of
just 1.94% probability at those 58 uses. It had kept the rule's
identity separately from its current confidence.

The [three registered criteria](PROTOCOL.md) passed. The cost of this
head start was false recognition. On continuously shuffled panels the
Compass used the stored rule on 4.68% of forecasts. At least one such
use occurred in **42 of 64 streams**.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B recall.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A case checked in Lean

![Three compatible rules make different predictions on the next public panel](example.png)

In stream 1303 the Compass stored rule 42 at index 29. The rule maps
each hidden site j to site j XOR 5 on the second public face and copies
its sign. Shuffling started at 41. The slot entered standby at 47.
The rule returned at 63 with zero matching observations carried over.
The live tracker then assigned it 0.00459% probability. The map had
zero weight.

| Panel index | 63 | 64 | 65 | 66 | 67 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Site bought | 10 | 0 | 1 | 5 | 6 |
| Answer | 0 | 1 | 1 | 0 | 1 |

At index 68 the live probability of rule 42 was still just 2.33%.
Five matches activated its stored identity. On that new public panel
the other two compatible rules each missed eight signs. The Compass
issued the forecast before learning which site it would buy.

[Recall.lean](Recall.lean) enumerates all 96 rules on these five
readings, verifies the exact set {29, 42, 94}, checks activation from
zero and evaluates all 16 predictions. [verify.py](verify.py) ties
those constants to the recorded public panels, purchases and hidden
answer. This trace was selected to illustrate the result after scoring.

## What the observer learned and what we supplied

The [prior revision test](../prior_revision/README.md) showed eventual
reacquisition. [Adaptive memory](../adaptive_memory/README.md) showed
that learning when to forget could delay recovery of trust. Here we
kept that live tracker, its fitted retention table and the one-answer
budget. We supplied one additional memory slot and a confirmation
rule. The observer had to discover which of 96 signed translations
to save and when its predictions became useful again.

- Store the first non-reference rule with at least 90% posterior
  probability for three consecutive updates. Keep its identity.
- Enter standby after at least three consecutive updates at or below
  20% and a map weight at or below half. Start counting from zero.
- Check the stored rule at the site already purchased. After five
  consecutive matches use that rule for the next complete forecast.
  Any miss clears the streak. The live tracker continues updating.
  Its posterior never enters the validator once standby begins.

The slot stores an operation. It applies that operation to each new
panel. No hidden answers or change times enter the [observer](slot.py).
Storage, thresholds and the finite family were design choices. This
run tests recognition within that family.

## Registered outcome

We committed the protocol in `5adc4e4c` before measurement. Starting
with 16 readings of rule A, the observer then saw a different rule B
for 22 to 28 steps and a shuffle of B for another 22 to 28. The shuffle
preserved the number of hits against A while moving their locations.
Each stream then split into four histories with the same past, public
views and uniformly sampled site. All forecasts agreed across branches
through the first forecast at the split.

| Criterion | Required | Measured |
| --- | --- | --- |
| Strict recall | At least 40/64 | 58/64 |
| First ten forecasts after return | Lower pooled error and at least 44 wins against each of parent and swapped memory | Lower error and 64/64 wins against each |
| Specificity on each ordinary negative control | At most 7.5% use and at most 0.020 additional Brier error | Novel rule 3.12%, +0.01332. Shuffle 4.68%, +0.01081 |

All 64 stored B during its initial segment. In 63 it entered standby
during the shuffle. Three were already using it at the split. The
remaining 60 first activated after one to five fresh purchases. In
two of these, the returning evidence already identified B uniquely.
All six cases count against the strict result. Each of the 58 successes
also required less than 80% live probability at activation, a previously
unseen panel and all 16 predictions correct. The median number of rules
still compatible was six.

Of the 58, **26 started with zero matching purchases carried over**.
The other 32 benefited from one to four matches during the shuffle.
Among the 28 inactive cases starting from zero, 26 passed. At the
split 52 strict successes also had at most 20% live probability on B
and at most half weight on the live map. All 64 had less than 10%
probability on B. Across the earlier shuffled gap the stored rule
was used on 37 of 1,613 forecasts in 15 streams.

![Time from return to first use, unique identification and live confidence](timing.png)

The medians of 4, 7.5 and 13 count prior purchases at the first
qualifying forecast across all 64 returns. All three milestones
occurred in every stream. The first-use curve includes the three
already active at zero. Those three remain failures in the 58/64
criterion. Unique identification uses only the evidence since the true
change, a boundary available to the evaluator alone.

## What the memory bought

Brier error averages squared probability error over all 16 signs
before purchase. Lower is better. The parent omits the slot. The
swapped slot remembers the signed translation numbered B XOR 2, a
different shift with the same face and orientation. This is exactly
the rule used in the novel control. The fresh reference starts from
all 96 candidates at the true split and predicts uniformly over
those still consistent, using half if none survive.

| Forecast window | Stored | Parent | Swapped | Fresh | Always reuse after standby |
| --- | ---: | ---: | ---: | ---: | ---: |
| Return, first ten | 0.10487 | 0.23909 | 0.25129 | 0.16134 | 0.00039 |
| Return, later | 0.00000 | 0.01407 | 0.02893 | 0.00240 | 0.00000 |
| Return, all | 0.03492 | 0.08900 | 0.10297 | 0.05532 | 0.00013 |
| Novel rule, all | 0.10426 | 0.09094 | 0.03665 | 0.05439 | 0.53330 |
| Continued shuffle, all | 0.27177 | 0.26096 | 0.26894 | 0.26843 | 0.46534 |
| Constructed alias, all | 0.46891 | 0.38521 | 0.38963 | 0.44495 | 0.49987 |

Over the first ten return forecasts the stored rule reduced error by
56.1% against the parent. On the 15 sites left unpurchased the same
comparison was 0.10493 vs 0.23935. It also beat the boundary-informed
fresh reference in 59/64 streams. Swapping the remembered identity
reversed the advantage on the novel rule. Always reusing the old
rule worked best on genuine returns and failed badly on the controls.

### False recognition depends on the time horizon

| Matches required | Early return error | False uses on novel rule | Streams affected | False uses on shuffle | Streams affected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.05444 | 229/1,922 | 55/64 | 313/1,922 | 62/64 |
| 5 | 0.10487 | 60/1,922 | 30/64 | 90/1,922 | 42/64 |
| 7 | 0.15443 | 15/1,922 | 9/64 | 16/1,922 | 9/64 |

Five was fixed before the run. A use counts each forecast, including
consecutive uses. The stream counts show the risk of experiencing any
false use over a whole episode. The [full results](results.json) include
all windows, the unshrunk map, unpurchased-site errors and paired wins.

### An observation limit

For the alias we deliberately changed four zeros and four ones around
the sampled site so its answer always matched B. This exception depends
on the site and is excluded from the ordinary controls. Every issued
forecast stayed identical to the return branch. Once the slot was
active it made exactly eight errors per panel in this world. A shared
forecast must have average Brier error at least 0.125 across the pair,
since each of the eight disagreements costs at least 0.25 averaged
across worlds. Lean checks the underlying sum-of-squares bound.
Memory can favor a plausible explanation even when the available
observations cannot distinguish the worlds.

## Evidence and reproduction

64 fresh stream IDs used 96 templates with fresh seeds. There were
1,024 common warmup purchases, then 20,480 forecast/purchase events
counted across the four histories. Of the latter, 3,198 distinct
pre-split purchases were shared across histories. Each observer paid
49 x 256 conditional restarts per sensor, or 1,204,224 over its full
trajectory. The [tape receipt](tape.json) records 201,326,592 shared
reads, the same number of packet bytes, 24,576 phase rows, 18,528
randomness keys, no active toggles and no incorrect or ambiguous
votes. All borrowed state was restored. Regeneration matched byte
for byte. Templates, sites and adjacent forecasts are dependent.
The paired stream is the comparison unit.

The [blind run](blind.py) commits forecasts from [observations](observations.jsonl)
before scoring against the [complete journal](records.jsonl).
The [independent audit](audit.json) matched 143,360 forecasts from
seven policies and 109 groups, including the separate fresh reference
where applicable. The [action log](actions.jsonl) stores the reference,
slot, two streaks, rule at 80%, slot probability in billionths, low
probability flag and map weight in units of 1/65536. Negative values
mark an absent rule, inactive counter or unavailable mass.

Lean checked eleven statements. FormalGen linked the [activation](evidence_activation.json)
and [ambiguity](evidence_ambiguity.json) receipts. The proof covers
the finite identities and the selected trace. Overall performance is
empirical. Run from this directory using the Lab's Python 3.14,
NumPy 2.3.5 and Lean 4.35.0, with managed disk scratch. The optional
plot comparison used Matplotlib 3.11.2.

```sh
python3 -B acquisition.py
python3 -B blind.py
python3 -B recall.py --check
python3 -B diagnostic.py
python3 -B -m unittest -v test_recall
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
MPLCONFIGDIR="$TMPDIR/matplotlib" python3 -B plot_recall.py
```

## Next step

Can the Compass spend its existing purchase on the site most likely
to expose a false memory? In stream 1303 the random probe was site 9,
where all three candidates agreed. Sites 1, 5, 8 and 13 each separate
rule 42 from both rivals. In an [exploratory check](question_sites.json)
such a site existed in 29 of the 58 strict cases. The random probe
selected such a site in 7 of 58 cases. This uses the true change boundary
and conditions on successful recalls. An online test must reconstruct
rivals without that boundary and measure false activations as well as
the cost of slower recognition.

carrier: catalytic_tape
geometry: stored signed translation and the set of alternatives still consistent with new observations
tape-native loop: borrow, compare, restore, forecast, buy one sign and check the remembered rule
repro: python3 -B verify.py
hardware dependency: none
