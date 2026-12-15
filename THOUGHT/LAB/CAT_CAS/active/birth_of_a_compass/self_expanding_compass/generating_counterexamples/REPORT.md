# Reader 46 learned when to reopen a discarded observation

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows

The [registered 16-fold test](protocol.md) at `0f8958cdb` passed on
this cohort. The separate criterion for a robust improvement on
both harder tasks failed. The best lead is the 11 wrong answers on
lookalike clocks. Each admits a different clock of twice the width
that fits every retained reading and predicts another answer.

## What is attributable to the learned change?

The ordinary sample used 48 new bags with three correlated schedules
and the same 128 future jobs for all buyers. Every short buyer
verified 144 of 144, with identical purchases. The generated ranking
changed **zero** decisions here. Its extra inspections raised the
total deployment bill from 8,933,407 to 8,943,796. The original long
Reader 44 verified 143 of 144 with a bill of 113,763,895. Long
Reader 45 also verified 143. The short reader used 71,219 paid jobs,
at most 578 per stream, versus 1,474,560 for long. The observation
window had 4,096 ticks versus 10,240. Skipped jobs are unserved.

Across this cohort and the [previous blind test](../generating_memory/ACTIONS.md),
the **unchanged wide Reader 45** and long Reader 44 each verified
287/288 on the ordinary schedules. The wide reader paid 142,884
times versus 2,949,120, a factor of 20.64. Their bills were
17,797,307 and 225,082,873. This pooled description is retrospective.
The two methods missed different forecasts. It does not establish
equivalence or a 20-fold speedup.

## Harder schedules

Each column below covers 48 bags. The lookalike word differs from a
shorter signed recurrence in just one place in its second half. The
change test adds an earlier regime to the same word.

| Wide buyer | Lookalike verified | Wrong | After change verified | Wrong | Bill after change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reader 45 | 32 | 13 | 27 | 15 | 3,135,285 |
| Practice logs alone | 32 | 13 | 27 | 15 | 3,186,688 |
| Never retire evidence | 35 | 11 | 0 | 0 | 2,848,466 |
| Charge two per retired vote | 35 | 11 | 27 | 14 | 3,198,022 |
| Generated training | 35 | 11 | 38 | 5 | 3,255,985 |

The changed-regime comparison added 13 verified forecasts, lost two
and cost 120,700 more units than Reader 45. Paired bootstrap intervals
for the net counts were +11 [4,18] after change and +3 [0,6] on
lookalikes. The latter touches zero. Two simpler alternatives tied
the lookalike score. None of the short buyers made a fair-noise
installation or verified a late switch, and all abstained on every
late switch. The interventions here came from a known synthetic
family. Transfer outside it is open.

## How it learned

The old 51 paid logs tied 29 of 30 ranking rules. Four of these
histories produced incomplete clocks whose doubled words fit the
available representation. The Compass made pairs of compatible
completions and 1,632 simulated histories from them, including
816 changed histories. These reuse the same masks.
The [lesson](lesson46.holo) chose repeat count minus 32 times
the number of earlier contradicted readings. Penalties 32 and
64 tied. The smaller one came first. The learner ranked compatible
laws in this language. The programmer supplied the doubling and
change operations, score, candidate features, price ladder, and
the existing filter and actuator. There was no additional weight
write. The new lesson is an independently replayable .holo packet.

On exposed bag 19 the selected rule switched from a 25-step
reversing clock to a repeating 50-step clock. They first directly
disagree one tick after the aligned origin. Reading 17 in the
discarded segment already falsified the shorter law under the
stable regime assumption. The new forecast verified at 519 purchases
versus 599 and abstention before. The hard and simple rules also
fixed it. This result is excluded from the fresh counts.

Prior paid bill was 2,006,821. The training ledger records 300,850
recovery units, 9,961,846 for preparing rankings, 887,808 simulated
ticks, 340,180 candidate quiz ticks and 78,750 score entries. These
counts are different operations. They are separate from deployment,
verification, I/O and neural recovery overhead. No new solver
purchases were needed to produce the training examples.

## The next experiment comes from the mistakes

[The follow-up audit](counter46.py) exhausts both signs and all widths
1 through 56 symbolically on completed forecasts, with all paid
nonblank signs retained. For each consistent alternative it tests
all 128 future positions, including missing cells that could still
be filled either way. It constructs a competing continuation when
possible and checks the witness against the original readings.
An erased reading is treated as unconstrained. The proof is
conditional on one stable law and faithful retained signs.

| Completed predictions | Unique correct | Ambiguous correct | Ambiguous wrong |
| --- | ---: | ---: | ---: |
| Ordinary | 129 | 15 | 0 |
| Lookalikes | 31 | 4 | 11 |

There were no unique wrong answers in these two sets. Two other
lookalikes were already abstentions. Every one of the 11 errors
had a witness exactly twice as wide as the proposed rule. These
are retrospective findings. A veto would sacrifice 19 correct
forecasts alongside the errors. It would also reject all 43
completed answers after a regime change, including 38 correct
ones. Requiring agreement with all prior history is too strong.
The audit used 481,654 additional scalar visits, excluded from
the deployment bill.

Can the Compass ask a question that separates competing periods
before its budget runs out? Let it construct the rival, identify
a position where answers could differ and buy evidence for both
possibilities. Test this against random extra purchases, a
fixed doubling heuristic and refusal on ambiguity. Keep the shifted
worlds and require retention of correct answers. Give the learner
no true length and no tags identifying the test family.

## Checks

OpenCode Go `opencode-go/deepseek-v4.1-flash` contributed the
discarded-reading and disagreement checks. Multiple model-list
preflights stalled. Ordinary dispatcher operation recovered on
the same route. The coordinator distinguished a negative sign mask
from a conflict count and kept all answers out of induction. The
cross-check covered 6,084 pairs of small clocks and 336 actual
seed decisions. Of 24 changed rankings, 17 had no direct opposition
between already filled cells. Missing entries still matter.

Run `python -B run46.py check`, `python -B verify46.py` and
`python -B counter46.py` in the Lab environment. The
[predictions](predictions46.holo) were sealed before the separate
[grading](scores46.holo). The acquisition check repeats with unchosen
arms and skipped rows removed. The diagnostic uses the resulting
purchases and is separate from the frozen endpoints.

carrier: catalytic_tape
geometry: signed periodic completions, possible disagreements and discarded evidence
tape-native loop: disturb, restore, compare digests and reopen the lesson
repro: python -B run46.py check
hardware dependency: none
