# The answer changes the next measurement

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic adaptive recovery with failed competitive advantage for compass-counterfactual/042

**Capability passed on both shapes. Competitive advantage failed on both.
STOP_LOCAL_TUNING.** Starting without target examples, the Compass
recovered 149 of 162 byte programs by the eighth question. It abstained
13 times. Every declaration passed external grading. Greedy collision
minimization recovered 155, and greedy entropy earned the highest
combined score for early recovery. No promotion.

[Plan](../../../../_research/gates/compass-counterfactual/042.plan.json) · [Protocol](ACTIVE_READS_TEST.md)
· [Registry](../../../../_research/gates/compass-counterfactual/042.result.json)
· [Paired costs](active_reads_pairs.json) · [Sealed transcripts](active_reads.holo)
· [Ledger](active_reads_ledger.json) · [Previous full-table study](relevance.md)

## An experiment that changed the outcome

The first input was (170,239,94,39,19) across all tasks. In elbow case
21 the oracle returned 13, leaving 515 possible behaviors. The Compass
then asked (119,53,63,8,97). In case 22 the same first question returned
33 and the Compass chose (238,22,100,77,251) instead. It made 28
distinct second choices across the census.

Force case 21 to take case 22's second question, then let it adapt
again. Both second questions returned zero. The forced question even
left fewer possibilities at first.

| After question | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Own choice | 515 | 163 | 86 | 39 | 3 | 1 | — | — |
| Forced second choice | 515 | 136 | 100 | 61 | 33 | 16 | 7 | 2 |

The identities of remaining hypotheses matter alongside their count.
The entropy policy also chose the forced question and succeeded in six
using different follow-ups. The benefit depends on the later policy.

## One frozen census

Cells below show **exact recoveries / deadline credits**. Recovery at
question t earns 9−t, one credit per deadline met. Each shape has 81
assignments. No arm declared a wrong answer on the grading panels.

| Policy | Fork | Elbow | Total exact | Credits | Paid target reads |
|---|---:|---:|---:|---:|---:|
| Two-step Compass | 72 / 357 | 77 / 391 | 149 | 748 | 697 |
| Entropy | 76 / 371 | 78 / 407 | 154 | 778 | 672 |
| Minimum collisions | 76 / 373 | 79 / 391 | 155 | 764 | 687 |
| Minimax | 76 / 360 | 78 / 375 | 154 | 735 | 715 |
| Fixed joint entropy | 62 / 268 | 69 / 324 | 131 | 592 | 835 |
| Random order | 42 / 171 | 50 / 233 | 92 | 404 | 984 |
| Another task's sequence | 54 / 221 | 66 / 279 | 120 | 500 | 916 |
| Only second question replaced | 71 / 348 | 75 / 381 | 146 | 729 | 713 |
| Renamed responses | 72 / 357 | 77 / 391 | 149 | 748 | 697 |

Both donor controls additionally depend on the 697 original live reads,
shared once. Whole-sequence replacement lost 136 and 112 credits by
shape. The 44 and 42 registered examples of divergent second choices
with improved credit are illustrative. The separate single replacement
lost 9 and 10 credits. The original choice won on 42 tasks, lost on 23
and tied on 97. Static design trailed by 89 and 67. Live recoveries by
deadlines 1 through 8 were 0,0,33,56,60,66,70,72 and
0,1,38,63,67,72,73,77. The strongest alternatives led by 16 credits
on each shape where a live lead of nine was required.

## What the learner had

The [selector](active_reads.py) simulated 26,880 expressions on a public
menu of 128 inputs. They produced 22,164 distinct prediction vectors.
Each actual answer came from a [one-row oracle](active_oracle.py). The
learner filtered incompatible predictions and chose the next input
without seeing any unbought target result. It stopped when one menu
behavior remained. The catalog, anonymous feedback rule, budget,
question pool, two-step objective and stopping rule were engineered.
The Compass chose the experiments and selected a surviving expression.
It did not invent the strategy, update weights or learn a grammar.
OpenCode Go DeepSeek Flash explored and reviewed the design. The
coordinator wrote and checked the implementation.

Each arm was charged 3,440,640 hypothetical scalar predictions per shape,
physically shared across both shapes and arms. The cost table counts
one decision per real read. The declared prior includes the true program.
A menu class can contain multiple expressions. Only the first was emitted.
After sealing, each emitted program was graded against 32 corners, 3,125
grid inputs, 8,192 fresh byte rows and three fixed image streams per case.
Equivalence outside these tests is open. Shared functions, probes and
images limit generalization. These are paired counts on a finite census.

## The invariant and its limit

For any surviving set, a question partitions the behaviors by predicted
reply. A group is guaranteed resolvable with one more question exactly
when it is a singleton or some available column takes distinct values
on every member. Necessity follows because a repeated value leaves two
members tied. Sufficiency follows by choosing that column after the
reply. The qualifying column may differ across replies. The sum of
qualifying group sizes is invariant under bijective response renaming.
All renamed decisions and decoded histories matched. A group that fails
this guarantee may still have answerable individual cases.

An exact two-question guarantee for the whole set requires covering
every member. **Prioritizing partial coverage can go wrong.** On the
first decision the best guaranteed count was zero, so entropy broke the
tie. A zero left 4,860 possibilities. The next question covered 32 and
left 2,598 on zero. Greedy entropy covered eight and left 2,220 on zero.

[Post-score inspection](read_zero_path.py) used the sealed traces and
simulation only. Of 31 cases beginning with zero, 12 ended unresolved.
Of 131 beginning otherwise, one did. Seven tasks returned eight zeros,
following precisely the same path.

    22,164 → 4,860 → 2,598 → 1,908 → 961 → 561 → 454 → 358 → 336

On the last step, question 52 covered five behaviors over a hypothetical
two steps, even though only one step remained. A zero left 336, more
than one additional byte could ever distinguish. Available question 8
covered none but would leave 223 on zero. This is a conditional comparison
of model predictions. No additional target answer was obtained. Even 223
need not be separable. No new policy was tried. The obstruction is the
gap between guaranteeing short completions on selected branches and
preserving progress on the branches the system actually encounters.

## Evidence and replay

Preregistration `8277cda4a`, source `103e2e836`. The AGS graph led to
[carrying compatible cuts](../self_expanding_compass/carrying_the_cut/REPORT.md).
The [board's shortcut warning](../../../../_refactor/handoffs/NEO-20261222033946.md)
motivated checking exactly what the learner could see. [Study 026](protocol_questions.md)
also separated adaptive recovery from beating a simple adaptive policy.

The [census](audit_active_reads.py) used 0.25 CPU seconds to simulate,
34.53 for selection and sealing, 8.96 for grading and recording. Elapsed
22.72 seconds, peak 420,704 KiB. [Independent verification](verify_active_reads.py)
used 34.83 CPU seconds to rebuild the library, verify queries, recompute
grades and check the decision. Full replay reproduced all three files
byte for byte. Run from this directory.

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_active_reads.py
../../../../../../.venv-linux/bin/python -B -W error audit_active_reads.py check
../../../../../../.venv-linux/bin/python -B -W error read_zero_path.py
```
