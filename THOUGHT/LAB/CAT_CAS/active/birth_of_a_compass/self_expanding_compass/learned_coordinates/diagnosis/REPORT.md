# When a coordinate change can help

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only

**The reader learned the eight-button cutoff on panels with one independent
cancellation. On the broader panels it tied the hand-written alarm.** The
[protocol](PROTOCOL.md) required fewer calls at equal or better performance,
so the transfer test failed.

## One device, four presentations

On seed `17000903`, the first 16 drafts found zero stable programs in all four
presentations. Each calibration matrix admitted one independent cancellation.
The old alarm called the editor on all four. The learned rule could tell that
one program was too long before spending a call.

| Presentation | Buttons in the cancellation | Editor | Newly separated pairs out of 28 | Fixed coordinates |
| --- | ---: | --- | ---: | ---: |
| Short | 4 | Call | 16 | 0 |
| At the limit | 8 | Call | 16 | 0 |
| Over the limit | 9 | Skip | 0 | 0 |
| Sealed twin of short | 4 | Call | 0 | 0 |

Only the closing response changes among the first three. The short panel and
its sealed twin have identical surveys. Both received the same 14 edits and
the same four-button proposal `[3, 2, 8, 0]` in zero-based numbering. On
the first it measured something new. On the twin it repeated information
already available. The reader installed it only on the first. See rows
127, 186, 89 and 24 respectively in [forecasts](forecasts.json),
[proposals](proposals.json), the [reader bank](learned.holo) and
[scores](scores.json). The example was selected after scoring.

## What the reader learned

The earlier [coordinate study](../FORMALGEN.md) showed that changing
coordinates can improve search. The question here was whether the reader
can diagnose a situation in which that change cannot help.

The EIGEN_BUDDY reader and relative editor stayed fixed. We supplied three
sets of public diagnostics and fitted three small trees. The training signal
was whether an edited second batch produced **more independent stable
programs** than an equally long fixed retry. Neither arm received a fixability
label or a held-out score. The 384 paired practice outcomes included
ten-line matrices constructed with cancellations of sizes 3 through 10.
The existing reader limit was eight. The learner chose the feature and
threshold from these outcomes. It did not invent the probe or the limit.

The [fitted tree](diagnosis.holo) has a simple decision rule on these panels.
If the first drafts already cover the available dimension, skip. If there is
only one independent cancellation and the drafts missed it, count the buttons
whose removal preserves the rank of the measured responses. Call if the
count is at most eight. On other deficits the fitted tree calls. Its
probability estimates use additional splits.

The reason is algebraic. Each button carries a binary response to changes
in the borrowed tape. In a stable program the selected responses XOR to
zero. A button can be omitted without reducing rank exactly when the other
responses can reproduce its response. Adding the button to that combination
gives a cancellation containing it. This works in both directions.

With a single independent cancellation, that test recovers its entire
support. Counting those buttons gives the length of the only nonempty stable
program. Invertible coordinate edits preserve every cancellation, so they
can help the reader find a legal one but can never shorten an overlength one.

[Lean](Omission.lean) proves the membership equivalence and the length
criterion under uniqueness and a correct span-membership probe.
Independently, the scorer enumerated **3,874,464 nonempty subsets** and
checked membership button by button across 352 presentations. This checks
the Python rank calculation on the tested matrices. The kernel proof
does not claim the reader will find a legal program or that it will reveal
new information.

## Decisions made before scoring

The prediction worker received only response matrices and sampling streams.
Each method had 16 first drafts, 16 further drafts, at most eight trials and
at most three installations. The comparison used the same streams.
The sham rerouted the editor's additions through a random permutation of
the lines, preserving trace length and donor counts. Every policy selects
from the same paired runs. Counts in the following rows are dependent.

| Test at zero initial rank on both members | Eligible devices | Call on legal and skip on long | Actual rank gains on legal / long | Result |
| --- | ---: | ---: | ---: | --- |
| Four buttons vs full length | 47 of 48 | 47 | 40 / 0 | Pass |
| Eight buttons vs full length | 42 of 48 | 42 | 30 / 0 | Pass |

The remaining devices already had a stable first draft on the legal member.
The two comparisons overlap on the same 48 underlying devices. Full length
was nine or eleven. The hand alarm, rank tree and passive tree each made
zero correct directional decisions in both comparisons.

| Mean squared probability error for actual rank gain, lower is better | Rank | Passive | Probe |
| --- | ---: | ---: | ---: |
| Four and full length | 0.29593 | 0.29346 | 0.07178 |
| Eight and full length | 0.31677 | 0.31145 | 0.10754 |

The first test required at least 24 eligible devices, at least 75% correct
directions, better probability error than both fitted baselines and strictly
more held-out distinctions than fixed and sham. The second required the
same sample and directional thresholds. Both passed. The four-button editor
found a stable program on 41 devices, including one where retrying also
worked. The rank **gain** occurred on 40.

| Eligible legal members | Attainable | Edited | Fixed | Sham | Wins / ties / losses vs fixed | vs sham |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Four buttons | 752 | 656 | 16 | 32 | 40 / 7 / 0 | 39 / 8 / 0 |
| Eight buttons | 672 | 480 | 0 | 128 | 30 / 12 / 0 | 23 / 18 / 1 |

Each held-out comparison starts with two distinct states tied under the
public reading. There are 28 per presentation. A new bit can separate
16 of them here. Distinctions on the same device are correlated.

All 48 overlength panels had an aggregate **unrestricted ceiling of 768**
and an **eight-button ceiling of zero**. The learned rule skipped all 48
editor calls. The hand alarm spent 602 edits. Both obtained zero. Skipping
the editor still allowed fixed retries and sensor trials. All 48 ended
with their queues spent. The scorer established the width limit independently.

## Transfer to the earlier panel families

| Fresh open presentations | Count | Probe calls | Probe | Hand alarm | Fixed | Always edit | Sham | Attainable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 36 | 1 | 960 | 960 | 960 | 960 | 960 | 960 |
| Partially mixed | 36 | 29 | 956 | 956 | 812 | 956 | 892 | 960 |
| Mixed | 36 | 36 | 896 | 896 | 120 | 896 | 228 | 960 |
| Dense | 12 | 12 | 300 | 300 | 16 | 300 | 32 | 332 |
| Total | 120 | 78 | 3,112 | 3,112 | 1,908 | 3,112 | 2,112 | 3,212 |

These are 48 base devices, with ordinary, partial and mixed presentations
of the same 36 and 12 further dense devices. Probe and hand alarm made
identical decisions throughout. The previous absolute-rank switch called
107 times for the same total. Against fixed coordinates, the new policy
won on 61 presentations, tied on 59 and lost on zero. Against sham it
won on 57, tied on 62 and lost on one.

**Why the transfer test failed.** Every open graph or dense panel had
four to six independent cancellations. Every one had more than eight
removable buttons, yet its shortest program used three to five. The
learned exception never applied. The editor provided the performance
gain over fixed coordinates. The new rule saved no calls over the alarm
here and required 1,500 extra single-button rank calculations.

There were 17 editor calls with no improvement in held-out distinctions
over fixed. In 12 of these cases editing increased stable rank anyway.
The other five saw no rank gain. This is an exploratory breakdown of the
78 calls. Optimizing rank alone can reward redundant measurements.

## Costs and controls

| Group and policy | Candidate edits inspected | Edits | Acquisition shots | Evaluation shots |
| --- | ---: | ---: | ---: | ---: |
| Matched four, edited | 338,592 | 690 | 7,374 | 2,624 |
| Matched four, fixed | 0 | 0 | 10,086 | 64 |
| Matched four, sham | 338,592 | 690 | 13,062 | 128 |
| Matched eight, edited | 300,575 | 570 | 7,812 | 1,920 |
| Matched eight, fixed | 0 | 0 | 9,132 | 0 |
| Matched eight, sham | 300,575 | 570 | 10,356 | 512 |
| Overlength, probe | 0 | 0 | 10,392 | 0 |
| Overlength, alarm | 309,340 | 602 | 14,496 | 0 |
| Open transfer, probe or alarm | 275,119 | 693 | 28,788 | 19,776 |
| Open transfer, fixed | 0 | 0 | 29,580 | 11,712 |
| Open transfer, always | 315,373 | 794 | 28,788 | 19,776 |
| Open transfer, sham | 315,373 | 794 | 32,316 | 12,864 |

The probe used 3,920 single-button rank recalculations across all cases
with zero extra survey shots. These computations are separate from editor
inspections. Evaluation uses fresh loans and costs more when there are
more installed instruments. Full pulse and shot counts are in
[scores.json](scores.json). The tables do not charge a deployed policy
for its experimental controls.

All 48 short/twin pairs had identical surveys, forecasts and proposed
programs. The probe called on 47 of the sealed twins. No calibration-only
rule can tell which twin carries the extra signal. Actual measurements
are essential. Across all three arms there were zero false separations
in 4,224 exact-copy checks and zero installations on 264 sealed
presentations, including the other 40 sealed graph cases per arm.
The [gate](certificates.json) verified 796 installations and 424 terminal
claims in ten batches, with 22,681,600 simulated tape cases checked
independently. All recorded loans were restored.

## A concrete next test

After scoring, a [two-relation counterexample](test_diagnosis.py) exposed
the limit of the removal diagnostic. Both matrices start with 12 basis
rows and the XOR of rows 0 through 8. The final row is the XOR of rows
4 through 11 in one and 3 through 11 in the other. Just one bit changes.
Both have rank 12 and precisely the same 14 removable buttons.

| Stable program lengths | Single-removal count | Group sizes from paired removal | Legal at eight |
| --- | ---: | --- | --- |
| 9, 9, 10 | 14 | 4, 5, 5 | No |
| 8, 10, 10 | 14 | 4, 4, 6 | Yes |

In this example the group of a button consists of itself and the buttons
whose joint deletion with it lowers rank. The complements of the three
groups have the three program lengths. This is a constructed illustration.
A fresh study could test whether the reader learns to request a second
omission only when one is ambiguous, with a budget for rank calculations.
The current reader has not learned that policy.

## Reproduce

From this directory with the Lab Python environment, PyTorch and Lean
4.35.0, run `python -B run.py check`. It regenerates training, blind
forecasts, all three continuations, measurements, scores, proofs and the
FormalGen chain, comparing the archived bytes before running the tests.
For the shorter evidence check, run `python -B bind.py check`.

The [FormalGen chain](chain.json) links `Diagnosis.omission` to
`Diagnosis.width` across seven exact fields, with a receipt for each
mechanism. It verifies the fixed measurements and arithmetic at this
cohort. The two empirical mappings are declared as assumptions.
The [proof record](proof.json) gives the separate general theorem checks.

| Checkpoint | Git commit |
| --- | --- |
| Protocol | `bd39ab71` |
| Learned diagnostics | `107b3501` |
| Blind forecasts | `487b1ca2` |
| Blind program queues | `6ed33108` |
| Certified banks | `1a68777b` |
| Scores and omission proof | `aa47fdd9` |

carrier: catalytic_tape
geometry: binary response masks, cancellations and retained partitions
tape-native loop: borrow, measure, undo, verify, restore and transfer
repro: python -B run.py check
hardware dependency: none
