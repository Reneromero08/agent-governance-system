# When a worse edit is a better question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules

**The reader isolated the correct edit rule after one trial in 119 of
128 cases.** A random trial did this 76 times and following the inherited
rule did it 71 times. After two trials the random strategy caught up
enough that the [registered discovery test](PROTOCOL.md) **missed its
10-point target**. The result supports more efficient diagnosis in
this setting. It gives weak grounds for preferring that diagnosis when
two trials are cheap.

## A diagnostic action that would be a bad repair

On calibration case 7, numbering from zero, the inherited and random
readers tried entry 461. Their change created six extra tied pairs.
Two candidate rules predicted that effect. The active reader tried
entry 376 instead. All twelve explanations predicted different effects.
This edit **created ten extra ties**. Only one explanation predicted
that. The instrument was restored after the trial. On the separate
installation the reader used the surviving rule and identified both
hidden signals, 87 and 377, followed by the flat control.

The reader did not seek damage. It sought a question that would
distinguish proposed explanations. In 49 of 128 cases its first edit
would have increased ties. In 47 of those it isolated a single rule.

## Which part was learned?

The [first stored reader](../learning_edits/edit1.holo) retained 737
examples of how the number of tied pairs changed after actual edits.
The [previous selection audit](../learning_edits/REPORT.md) found a
useful rejected program. Here we went back to the first packet and
supplied a different way of expressing an explanation.

The [synthesizer](hypotheses.py) forms a difference of two short integer
comparisons on initial separation g and signed movement u. After
collapsing identical predicates on the 136 legal bins, 111 predicates
give 12,321 ordered pairs. Only twelve distinct voting programs
reproduce every archived aggregate. The selected expression reduces to

    1[g = 0] − 1[g + u = 0]

for each moving pair that agrees on the other readings. This credits
breaking an existing tie and debits making a new one. It covers all
eight movement sizes. The independent checker tests all legal bins.
The analytic control, available to the evaluator, implements the same
rule directly. It spends no diagnostic trials.

The reader synthesized the surviving programs and chose the specific
edits. The comparison language, the rule for minimizing remaining
disagreement and the decision to revisit the archive were supplied.
This branch uses the original native weights, the two-frame tables
and the earlier learned baseline. The new programs travel in a
separate executable packet. There is no further neural fit in this
branch. The new test cases are fresh mixed-amplitude installations
from the same generator. This leaves the independent fourth family
untouched.

## What transferred

One unit pairs a calibration catalogue with a different installation.
After at most two diagnostic trials a surviving rule can try to build
an instrument within 16 edits. Success requires full separation of
1,301 labels and exact cold use on two hidden signals and a flat
control. Failures and unresolved cases remain in the denominator.
Additional calibration trials only measure the recovery curve.

| Reader | Isolated by trial 1 / 2 / 3 / 4 | Trials used through 2 | Discoveries after restart |
| --- | ---: | ---: | ---: |
| Active disagreement | 119 / 128 / 128 / 128 | 137 | 126 / 128 |
| Random first option | 76 / 124 / 128 / 128 | 180 | 122 / 128 |
| Inherited improvement rule | 71 / 123 / 128 / 128 | 185 | 121 / 128 |
| Direct formula | Supplied | 0 | 126 / 128 |

The primary gain over random was **3.125 percentage points**, four
wins and zero losses. Its paired 95% bootstrap interval was 0.78 to
6.25 points on 10,000 draws. The gain over inherited was 3.91 points
with an interval of 0.78 to 7.81. All three diagnostic methods chose
the same rule when they reached a singleton. Two installations defeated
the full rule within the discovery budget. The one-trial recovery curve
is a secondary outcome. Changing the cutoff now would change the test.

Each diagnostic trial scores 16 choices against all 12 hypotheses plus
the native policy. Through trial two the active reader examined 552,428
pair contributions, random examined 732,542 and inherited examined
750,652. Including the extra diagnostic trials the readers used 137,
184 and 190 trials respectively. Disagreement selection additionally
counts predicted bins across surviving hypotheses. These are counts
of work, without a claim about relative wall time.

For discovery the active and direct readers each used 939 full trials
including starts, 12,976 candidate evaluations and 3,190,293 pair
contributions. Each retained 96,768 table bits and acquired 1,134
totals from 2,322,432 simulated rows after restart. The [results](results.json)
record the same counts for each comparator. The two packets occupy
451,126 and 362,823 bytes. The audit repeats the discovery paths,
computes effects by explicit signed enumeration and checks the
chosen queries against an independent count of ordered hypothesis
pairs. Separate controls reject inconsistent and uninformative data.

## Replay

The [protocol](PROTOCOL.md) was committed at `bfc07c64` and the code
at `4805f668`. The [diagnostic commitments](choices.holo) at `a14cf930`
preceded opening the discovery catalogues. The [instruments](instruments.holo)
at `5934f7fe` preceded generation of the follow-up signals.
Run `python -B run.py check` in the Lab Python environment with Lean
4.35.0 on PATH. FormalGen checks the [three Lean obligations](Rivals.lean)
for truthful elimination, singleton correctness and the local pair
identity. Correct hypothesis coverage and unchanged tape state are
tested separately in the executable replay.

The next question is whether the reader itself can learn when to
diagnose, when to repair and when the cheap existing rule is adequate.
Use independent acquisition costs and score the cost of a verified
discovery, including the cases where diagnosis has no value.

carrier: catalytic_tape
geometry: partitions of competing explanations under a reversible counterfactual edit
tape-native loop: borrow, disturb, infer, undo and verify restoration
repro: python -B run.py check
hardware dependency: none
