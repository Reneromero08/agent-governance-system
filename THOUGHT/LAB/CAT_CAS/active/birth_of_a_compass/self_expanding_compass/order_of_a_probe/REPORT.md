# Learning to put the right question first

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners

The [reader](reader.holo) selected a decisive experiment in **192 of
192** mixed devices. Its predecessor did so in **92**. Averaging the
same learned predictions across orders returned the score to **92**.
The hand-written gap test also got **192**. On another 64 devices,
none of the offered experiments could distinguish the explanations.
A [retrospective audit](closure_audit.py) shows that even multiplying
arbitrarily many existing signs could fix only **7 of 64**.

## What changed

This is a branch from the three unresolved explanations in
[the previous learner](../value_of_a_trial/learning.holo).
[Recall](../remembering_evidence/REPORT.md) already recovers two
equivalent surviving explanations from a more distant catalogue.
Here that catalogue was withheld. A diagnostic is useful only when
the evidence eliminates the last behavioral disagreement. It earns
no credit just for making the rules vote differently.

The [learner](learn_order.py) grouped 768 prior paid tests by device,
side, multiset of questions and archived features. In 762 groups
it found one conflict. In group 4 on side 1, question order
**0, 1, 4** defeated the waiting planner. The order **4, 0, 1**
let it succeed. The fixed-pair planner worked both times. This
triggered a search for a failure predictor conditional on the fixed
planner succeeding.

Of 1,152 development receipts, 203 met that condition. Out of 2,916
programs, 72 tied at one mistake. All preferred the first maximizer
of a score for a single question. They looked for a drop in the best
joint score when forced to include that question. Both scores use
signed sums of public separation counts. The reader kept every
minimum-loss program and used their votes to rank new experiments.
I supplied this language, the trigger, training objective, product
construction, compiler, optimizer and test families. The search
selected the coefficients, tie direction and sign of the comparison.

An [independent recount](explain_order.py) reproduced every training
loss. All 72 distinguished both orders and failed on the same
[case](residual.json), development group 13, menu 13. Both planners
succeed there. The first question the waiting planner selects leaves
36 conflicts on each reply. Position 6 clears one branch and position
0 clears the other, using zero-based indices. A single common second
question cannot do that job. No two of the 203 examples have the
same complete vector of predictions with conflicting outcomes.
There may be room to improve by combining programs.

## Native update and checks

The exact set takes a 12-bit count and 483-bit subset index. The
first fit with 495 new scalar responses stalled near 4.9 × 10⁻⁶
maximum residual and was rejected. I added a packing retry during
development. From the original weights it selected two bits per
prompt, fitting 248 new responses and 655 constraints on old
responses together. Error fell to 8.88 × 10⁻¹⁶. This trades
precision for fewer prompts. It gives no general capacity bound.

The accepted update changed 2,096 parameters. The reader decodes
the set from the weights relative to the parent, with width supplied
by the packet. The parent decodes to the empty update. The old
ranking and earlier instructions survived. The [retention check](scores.json)
reproduced 384 trees, 144 controls and 15 external tasks. FormalGen
verified the four [Lean claims](Order.lean) about identical inputs,
the restricted maximum, strict loss and the common follow-up.
A strict loss can coexist with an adaptive solution. Neither the
performance figures nor Python correctness follow from the proofs.

## Matched experiment

One purchased diagnostic per arm per source. The last column is the
independent ceiling over every rotation of every pairwise sign product.
The last row was a stress test.

| Source, 64 each | Learned | Previous | Random disagreement | Average over orders | Simple gap | Possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 contexts | 64 | 28 | 31 | 28 | 64 | 64 |
| 8 contexts | 64 | 29 | 22 | 29 | 64 | 64 |
| 16 contexts | 64 | 35 | 23 | 35 | 64 | 64 |
| Earlier inquiry generator | 0 | 0 | 0 | 0 | 0 | 0 |

The learned and previous rankings chose different trials 179 times.
Paired gains at increasing mixed scales were 56.25 points
(95% interval 43.75 to 68.75), 54.69 (42.19 to 67.19) and 45.31
(32.81 to 57.81). All three passed the [registered test](PROTOCOL.md).
Intervals resample sources for a single fitted lineage. The simple
rule counts only pairs requiring different answers within one
context. It matches the ensemble at every scale.

The [sealed trials](picks.holo) covered 58,717 candidate orders.
Each arm used 45,056 input signs and 22,528 checks of constructed
signs. For the learned arm, the two diagnostic planners evaluated
16,293 options and used 47,104 deployed readings, versus 16,249
and 68,416 for the previous ranking. Failed trees do not deploy.
Shared receipts are billed per arm. Computation differs across
searches. The learned arm also tested its 72 predictions per order.

For the next [sealed task](plans.holo) per source, the new reader
completed 192 and abstained on 64. The previous one completed
92 and abstained on 164. From the original three explanations,
requiring unanimity deferred all 256. Majority, direct and exact
controls each solved 256. There were zero wrong nominations.
Abandoning unanimity works here because two syntaxes duplicate
the correct vote. Better diagnosis has yet to beat those controls.

## Why the fourth family resisted

[All 31,680 orders](plans.holo) divided the votes, yet both
planners always worked. Each source has two contexts, each with four
answers and two copies per answer. A binary question can separate
at most 16 pairs per context. Reaching that many *conflicting* pairs
requires a balanced cut and agreement between identical copies.
An existing question already reaches this maximum. A new last-place
scorer cannot matter, and offering more second questions cannot
spoil a successful first one. To defeat waiting, the new question
must tie for first place and prevent some branch from finishing.

Up to global sign, there are 6² / 2 = 18 candidate maximizing cuts
per source. I enumerated them after scoring and verified the planner
outcomes with a second conflict implementation. Each source admitted
three or four useful cuts consistent with its input signatures.
Every product of signs reduces to a subset by cancellation. Among
all 1,023 nonempty subsets per source, four sources first admitted
a useful product of length three, one at length four and two at
length five. **57 admitted none.** This bound assumes appending one
sign, retaining the original questions, prices and planners. The
[closure census](closure.json) is an upper bound. The learner has
not constructed the alternative questions.

Next test whether the reader can discover from fresh development
data that the product family is insufficient and construct a more
expressive operation using only available inputs. Keep this inventory,
the 364 earlier misses and every other evaluation outcome out of fitting.

## Reproduce

Protocol `41ce2ed8`, frozen code and development note `be5c0fc3`,
reader and choices `08af2c72`, downstream decisions `163631f9`.
Use Lab Python, deterministic single-thread linear algebra and Lean
4.35.0. Run `python -B run.py check` for the cold replay and
`python -B closure_audit.py check` for the retrospective bound.
This is software calibration and makes no physical access claim.

carrier: catalytic_tape
geometry: a family of scoring programs on ordered questions and the experiments they distinguish
tape-native loop: acquire signed replies, reverse the disturbance and verify restoration
repro: python -B run.py check
hardware dependency: none
