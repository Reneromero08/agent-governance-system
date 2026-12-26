# Can the Compass choose a question that exposes its own mistaken recall?

**Yes, when a different stable rule takes over.** Choosing where to look
cut false uses of the stored rule from **98 to 11** across two replacement
conditions, with the same one-answer budget. When the original rule
returned, the Compass correctly reactivated it within five new answers
in **63 of 64 streams**, versus 61 with uniform sampling.

The price was a small increase in forecast error under both replacements.
A site where every rival contradicts memory is an excellent test of
memory. Their unanimous answer cannot distinguish those rivals from one
another. That distinction matters for deciding what to ask next.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## One choice you can inspect

![Site 3 supplies a misleading match. Site 8 separates the memory from all three rivals.](challenge.png)

Stream 1503 at panel 91 is a matched comparison on the **uniform history**.
The old rule 2 had matched the last four answers. It had missed the one
just before those. Exactly three translations fit all five observations.
The evaluator knows rule 0 is now true.

| Question | Stored rule 2 | Rule 0 | Rule 9 | Rule 85 | Effect |
| --- | ---: | ---: | ---: | ---: | --- |
| Site 3, bought | 1 | 1 | 0 | 1 | Count reaches five and memory takes over next panel |
| Site 8, proposed | 0 | 1 | 1 | 1 | Count would reset to zero |

Only site 3 was paid for in this history. The second row comes from
scoring the already chosen alternative against the hidden panel. Sites
10 and 13 also separated all three. Site 8 came first scanning from 3.
[Lean](Challenge.lean) enumerates the 96 rules on the five observations,
checks both counts and proves a general fact. If a site contradicts memory
under every supplied rival, maximizing the disagreement count finds one.

## What changed

The [previous experiment](../rule_recall/README.md) stored a rule separately
from the live tracker's confidence. This run keeps its observer and
five-match activation threshold. Each of 64 fresh streams starts with a
reference A, switches to a signed translation B, then scrambles B within
A-sign groups on every step. After a second hidden change, B returns, its
shift changes, its source changes, or scrambling continues. These worlds
share the prefix. All 64 stored B and entered standby in the scrambled gap.

Each prediction covers 16 sites before the observer gets one answer. Once
the stored identity enters standby, the [planner](questions.py) keeps the
last five paid pairs since standby, including misses. It filters the
supplied family of 96 translations by those pairs. It sees neither change
time and never receives the other histories or their scores.

- **Uniform** buys an independent random site.
- **Challenge** buys the site with the most surviving rules predicting
  the opposite of the stored sign, even when memory has already been
  excluded by the window.
- **Split** buys the most even partition of the survivors by predicted sign.
- **Late** challenges only once the archive is already in use.

All policies start from the same random site and scan forward cyclically
to break ties. All use the same tracker on their own evidence. This is a
supplied query rule in a finite model family. The experiment tests whether
it works without privileged timing. The observer did not invent the rule.

## Registered results

The [protocol](PROTOCOL.md) was committed at `f3b21ac9` before generation.
All three empirical criteria were met. Each negative condition has 1,930
post-change forecasts per policy. A false use is any forecast taken from
the archive in a negative world, including consecutive uses. Affected
streams count any such event once. The stream is the paired unit.
Shared histories and repeated panels preclude independent-trial inference.

| Condition | Uniform uses | Challenge uses | Split uses | Late uses | Affected streams, uniform to challenge | Fewer / tied / more uses |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Changed shift | 43 | 3 | 38 | 28 | 16 to 3 | 15 / 48 / 1 |
| Changed source face | 55 | 8 | 46 | 31 | 24 to 4 | 23 / 39 / 2 |
| Continued shuffle | 84 | 75 | 72 | 69 | 33 to 34 | 24 / 20 / 20 |

The two stable substitutions each exceeded the required halving. Their
combined reduction was 88.8% over 3,860 forecasts per policy. Shuffle
shows the limit. The false-use rate declined from 4.35% to 3.89%, yet
one more stream experienced a false use. During the preceding scrambled
gap, 44 uses in 17 streams fell to 29 in 14 over 1,565 forecasts.

| Return measure | Uniform | Challenge | Split | Late |
| --- | ---: | ---: | ---: | ---: |
| Inactive at change, correct use after 1 to 5 new answers | 61 | 63 | 61 | 62 |
| Strict recall while the fresh evidence is ambiguous | 61 | 57 | 60 | 62 |
| Mean answers to first use including immediate uses | 4.05 | 4.09 | 4.22 | 4.13 |
| First ten forecasts, Brier error | 0.10660 | 0.10576 | 0.10956 | 0.10911 |

Every stream eventually used the correct stored identity on return. One
challenge stream and three uniform streams already had the archive active
at the change. Of 63 prompt challenge returns, 30 began with zero carried
matches and 33 with one to four. In six of the 63 the purchases had already
identified B uniquely, so they fail the stricter test of recall before
rediscovery. See [per-stream records and all windows](results.json).

| Brier error, lower is better | Uniform | Challenge | Split | Late | Common unpurchased sites, uniform to challenge |
| --- | ---: | ---: | ---: | ---: | --- |
| Scrambled gap | 0.27998 | 0.28209 | 0.28588 | 0.28036 | 0.28045 to 0.28300 |
| Return | 0.03535 | 0.03507 | 0.03633 | 0.03618 | 0.03624 to 0.03579 |
| Changed shift | 0.09618 | 0.09804 | 0.09348 | 0.09251 | 0.09566 to 0.09892 |
| Changed source face | 0.09774 | 0.10495 | 0.09554 | 0.09058 | 0.09710 to 0.10607 |
| Continued shuffle | 0.27191 | 0.26690 | 0.26967 | 0.27075 | 0.27171 to 0.26639 |

The two error increases stayed inside the registered 0.020 tolerance.
Error rose on 36 of 64 changed-shift streams and 37 of 64 changed-face
streams. Late had the lowest error for both substitutions, with more
mistaken uses than challenge. Scores include all 16 sites. The last
column excludes the union of all four purchases on each panel.

## Holding the history fixed

On uniform histories with four or more consecutive matches, the evaluator
counted how often the next answer would contradict the stored rule.

| Condition | Eligible panels | Uniform | Proposed challenge |
| --- | ---: | ---: | ---: |
| Changed shift | 89 | 49 | 75 |
| Changed source face | 100 | 47 | 81 |
| Continued shuffle | 154 | 71 | 72 |

Across both coherent controls, challenge exposed 156 contradictions
versus 96 in the same 189 opportunities. Over all 3,860 standby panels
in those worlds it exposed 3,302 versus 2,022. No counterfactual answer
reached an observer. Shuffle offers little reliable structure to target.

The original diagnostic counted 7 hits among 29 opportunities in 58
strict returns. On the new uniform histories, 28 of 61 strict returns
had a site separating the stored rule from all fresh alternatives.
The uniform site captured **6 of 28**. The online challenge proposal
captured **26 of 28**. Only the evaluator knew which observations were
fresh. This comparison is conditional on strict uniform recall.

## Why forecast error rose

These [error and timing checks](diagnosis.json) and [unanimity counts](unanimity.json)
are exploratory. Ten of the eleven false uses under coherent substitution
came before the observer had five answers under the new rule. The other
came after exactly five. On shuffle, 67 of 75 came after at least five.

We can score the live tracker alone on the exact histories each policy
created. Subtracting its loss from the issued loss gives the extra cost
of archive use. The two changes sum to the total error difference.

| Challenge minus uniform | Live tracker | Extra archive cost | Total |
| --- | ---: | ---: | ---: |
| Changed shift | +0.00985 | -0.00799 | +0.00186 |
| Changed source face | +0.01716 | -0.00995 | +0.00721 |

The median time to 80% live mass on the replacement rose from 13 to 14
answers in each condition among streams reaching that level. One challenge
stream, 1521 on the changed face, never reached it. The live tracker's
gain update was designed for uniform sites. Adaptive choices can change
both the information received and the calibration of this update.

After five answers from a stable replacement, 3,141 challenge panels
still had multiple rules matching the recent window. The chosen question
made all survivors give the same answer on **1,152 panels (36.7%)**.
Every one contradicted memory. The uniform proposal on these *same*
histories produced unanimity only 274 times (8.7%). An even-split proposal
always distinguished at least two candidates. These counts describe the
recent candidate list. An answer can still affect other live hypotheses.
The counts alone do not isolate the cause of the error increase.

## Evidence and reproduction

[Acquisition](tape.json) used 6,144 panels with 201,326,592 shared reads,
the same number of packet bytes, 24,576 phase rows and 18,528 randomness
keys. All borrowed state was restored. Zero votes were incorrect or
ambiguous. Each trajectory pays for 49 signs with 256 conditional
restarts each per panel, for 1,204,224 restarts total. Computing candidate
sets and scoring other sites offline are outside the purchase budget.

[Paid observations](observations.jsonl) contain only the public word,
random starting site and each observer's own pair in world-major order,
then policy order as listed above. The [actions](actions.jsonl) list the
eight [parent fields](../rule_recall/README.md), survivor count, proposed
challenge, proposed split and actual site. The first 16 training panels
have no forecast. The [blind replay](blind.json) agrees with the online
purchases. The [independent audit](audit.json) reconstructed all 81,920
decisions, 163,840 probability vectors including live comparators, and 52
score groups using signed margins and sets. FormalGen verified two linked
[selection](evidence_separation.json) and [example](evidence_counterexample.json)
receipts. The six Lean statements cover finite properties and the example.
Performance across streams remains an empirical result.

Run here using the Lab Python 3.14 environment, NumPy 2.3.5, Lean 4.35.0
and managed disk scratch. The optional plot uses Matplotlib 3.11.2.

```sh
python3 -B acquire.py
python3 -B purchase.py
python3 -B challenge.py --check
python3 -B diagnosis.py
python3 -B unanimity.py
python3 -B -m unittest -v test_challenge
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
MPLCONFIGDIR="$TMPDIR/matplotlib" python3 -B plot_challenge.py
```

## Next step

Test a policy that usually splits the remaining rules and switches to
challenge just before a fifth match could reactivate memory. Compare with
a uniform fallback at the same threshold. Use fresh streams to measure
whether both avoid false recall while learning a replacement faster.

carrier: catalytic_tape
geometry: competing partitions for testing memory and identifying its replacement
tape-native loop: borrow, compare, restore, forecast, buy one sign and check the remembered rule
repro: python3 -B verify.py
hardware dependency: none
