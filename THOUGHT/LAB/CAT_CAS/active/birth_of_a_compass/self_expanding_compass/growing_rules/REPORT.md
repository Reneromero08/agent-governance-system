# The Compass learned to plan two readings together and lost flexibility

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue

**One genuine change. The second attempt kept the same program.**
The first update solved 128 of 128 new devices with misleading choices.
The inherited rule solved 60. The new rule also failed on all 128
diagnostic devices where the old rule was perfect. Keep both programs.
The [long-term moonshot](../RECURSIVE_BOUNDARY_EXPANSION.md) is active.

## The mechanism it selected

The [unchanged starting packet](../shared_measurements/shared.holo)
ranked questions by the number of conflicting answers they separated
within each possible receiver context, divided by cost. On a fresh
development sample it solved 12 of 24. On device number 1 (zero based)
all 108 one-question rules failed. The [record](growth1.holo) keeps
the whole menu, failure tree and individual root decisions.

The learner tried 107 ways to put a different score before its existing
one. The best solved 20 development cases. Simply allowing it to
consider a pair of readings under its old price penalty solved 12.
On proposal 150 the learner found a program that solved all 24.
It ranked single and paired questions by the number of conflicting
answers they separated, dropping the price divisor while retaining
the hard cost ceiling. On a separate validation sample the score
went from 11 to 32 out of 32. It spent 207,603 component scores on
3,600 candidate trees in addition to diagnosis and validation.

I supplied the product operations, the grammar, the decision to try
composition after a counterexample, and the training and admission
procedures. The learner chose when to trigger the search, which
composition to keep and whether to write it. It used 1,242 derivative
rows to change 2,096 native EIGEN_BUDDY parameters. A 15-bit expression
can be read back through phase prompts. Both readings remain available
individually under the original interface. This is a change in
planning and representation. It introduces no physical observation.

## Cold comparisons

| 128 fresh devices per row | Original | Any of 108 per device | Wider fixed score | Learner reset | Fixed joint rule | Updated | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Six misleading alternatives | 60 | 81 | 98 | 128 | 128 | 128 | 128 |
| Identical individual profiles | 88 | 88 | 88 | 88 | 128 | 128 | 128 |
| Six contexts and ten misleading alternatives | 18 | 18 | 18 | 18 | 128 | 128 | 128 |
| Second question depends on first reply | 128 | 128 | 128 | 128 | 0 | 0 | 128 |

The first primary gain was 53.1 percentage points, paired bootstrap
95% interval 44.5 to 61.7. Giving the original price rule the same
pair menu also yielded 60. Across the first three groups the learned
program completed **197 cases** for which no previous scalar ordering
worked. The simple fixed pair control built identical trees throughout.
Planning took 7,680 scores versus 3,968 for the original and 5,626
examined splits for exact search in the first population. The extra
computation matters. All readers kept the same physical budget.

The changed program solved all 24 development cases on the next
population, so it correctly declined to edit itself. The original
launch script treated this as an error because it assumed a second
promotion. The [one-update procedure](ONE_UPDATE.md) preserves the
no-change record and the two original comparisons. **The second
primary gain is zero** and the two-improvement criterion fails.
Transfer gains over the starting procedure are separate.

All 48 controls passed. Every successful tree was exercised from a
sealed packet on each possible state and all four follow-ups. The
[auditor](verify_growth.py) rebuilt the selected programs from pair
counts, checked each query and loan and replayed the older trees,
responses and outside discoveries. [FormalGen and Lean](Grow.lean)
cover ties, joint partitions, the mixed-bit obstruction and restoration.
The physical replay and learned changes were checked empirically.

## Where it fails

The last group needs a different second question on each branch.
Every fixed pair leaves a collision somewhere. The earlier rule waits
for the first reply and then selects the second question. Its old
behavior is recoverable from the new weights. Automatic selection
between the two procedures is still missing.

## A blind spot in the diagnostic

In a [separate diagnostic](collision.py), I supplied a fresh mix of
12 tied-profile and 12 adaptive devices at offset 30000. For validation
I used 16 each at 40000. No main test examples were included. The
existing procedure looked for one device that defeated every old rule.
It found none and proposed a different single rule. That proposal
improved 16 to 29 of 32 but sacrificed three existing wins on that
same validation set. There were no separate older validation sets
in this diagnostic. No new parameters were written.

For the first device with an unavoidable bad tie and the first
adaptive device I enumerated **all 23,544 expressions**. These include
both measurement widths and all lists of one or two priorities among
108, even duplicate priorities. An independent implementation
checked all 47,088 decision trees. The first device admits 2,610
expressions and the second 8,712. Their intersection is empty.
[The exact two sets](collision.json) use one bit per expression.

A learner checking whether each device admits some program can miss
that no single program solves all devices. The next experiment must
preserve the conflicting family, discover a choice between procedures
from public data alone, and test the resulting choice on fresh devices.
This is a limit of the declared grammar and tie order. It says
nothing about impossibility for arbitrary learning algorithms.

## Reproduction

The [protocol](PROTOCOL.md) is at `d1cfc54c`, the frozen learner and
scorer at `816f6e37`, updated packet and no-change receipt at
`48226094`, the evaluation amendment at `c4adef67` and [tree
commitments](trees.holo) at `8a1ad628`. Run `python -B run.py check`
with Lab Python and Lean 4.35.0 to reproduce training, the no-op,
all 560 cases per arm, [deployments](cold.json) and [scores](scores.json).
Use `python -B collision.py check` for the independent follow-up.

carrier: catalytic_tape
geometry: the intersection of families of valid planning rules
tape-native loop: borrow, read signs, undo and verify restoration on all deployed paths
repro: python -B run.py check
hardware dependency: none
