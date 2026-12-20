# Reader 82 | Which failures teach a different repair?

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped because the twelve-row panel missed the margin

[Protocol](protocol82.md) · [Gate](../../../../../_research/gates/compass-semiosis/005.result.json) · [Counts](counts82.json) · [Traces](traces82.json)

## A repair the other policies missed

On machine 780001 with target 0 and guard 1 the inherited controller
tried switch 0. Neither lamp changed. The runner-up, static posterior
and binary failure posterior all picked switch 3. It also did nothing.
The exact update picked switch 4, the only switch that worked. Before
observing the outcome the controller had already computed three responses.

| First intervention | Fallback |
|---|---:|
| Neither lamp changed |4|
| Only guard changed |2|
| Both changed |3|

This is a contingent plan. We supplied the generator family, probability
update and scoring rule. The Compass selected the switches without seeing
the masks, future replies or a repair label. It revised beliefs for this
decision only. It did not learn a new update rule or persist the revision.

## One frozen trial

Every policy shared the same first test, paid one credit, then executed
one switch, repeating successes and replacing failures. Each reset is
scored on actual target change with guard stable. Total successful repairs
include identical first successes. Each structured row covers 256 machines
with 30 goals each. The last two rows reuse the same 64 independent
machines and differ only in the assumed model.

| Visible data | First successes | Runner-up | Static | Failure bit | Exact failure | Gain / harm vs bit |
|---|---:|---:|---:|---:|---:|---:|
| Six rows |2811|3695|4022|4110|4153|80 / 37|
| Twelve rows |3808|4422|4773|4810|4822|30 / 18|
| Independent, correct prior |487|834|859|859|859|0 / 0|
| Independent, sparse prior |487|834|818|794|817|111 / 88|

The exact policy rescued 1,342 of 4,869 failures and 1,014 of 3,872.
It changed the failure-only choice 488 and 293 times respectively.
Only 43 and 12 net gains can be credited to extra failure detail.
The threshold was 39 **in each panel**. No promotion. These are finite
paired counts. Goals within one machine share evidence. Panel sizes of
six and twelve use different seeds, so this comparison cannot isolate
the effect of doubling evidence.

In Reader 81 credits the exact arm scored −1,420 and +11,960
(20 times successes less 11 times goals). Forced intervention can lose
to skipping. This study isolates repair selection at fixed spend.
On independent tables a matched prior caused zero rerankings. With a
wrong sparse prior the same data produced 535 changes versus failure
alone. The apparent 23-repair gain there still fell 42 short of matched
control. Apparent gains over a weak model can be misleading.

## What survives the change of representation?

Write J(h,b) for the probability that first failure pattern h occurs
and another switch b repairs the system, conditional on visible data.
Knowing only failure selects a single b maximizing the sum over h.
Knowing the pattern adds the following expected repairs per task.

    sum_h max_b J(h,b) − max_b sum_h J(h,b)

The gap is zero exactly when one fallback is optimal in every possible
failure branch, allowing ties. Each branch regret is nonnegative, so
their sum can vanish only if they all vanish. [Lean](Fallback.lean)
checks that arithmetic step and preservation of weak order under positive
or zero scaling. The probabilistic model and simulator remain Python.

The gap was positive on 6,008 and 4,967 goals, yet its sums were only
31.72 and 19.51 expected additional repairs. Both are below 39 even
under the supplied model. Knowing which action wins can matter very
little when the runners-up are close or the decisive branch is rare.
The matched independent prior has zero gap. A useful next question is
whether the Compass can choose the **first** test by the quality of its
possible second moves. Here the first switch was frozen.

## Evidence and replay

[Reader](reader82.py) weights each consistent projection of size k by
2 raised to minus the number of distinct observed cells divided by
the binomial coefficient (8 choose k). Common factors cancel. Two
different one-switch neighbors either project to separate cells or
both project to the known origin. This permits exact integer joint
weights without enumerating complete truth tables. Different switches
can both work, so their scores need not sum to one.

[Harness](run82.py) seals branches before reading sandbox outcomes.
Each trace stores seed, target, guard, first switch, observed pattern
(2 times target change plus guard change), runner, static, binary,
fallbacks for 0/1/3, positive gap flag and four success bits in table
order. [Audit](audit82.py) adds hypothetical readings directly to cell
maps to check branch optimality on both structured panels and the null.
It independently checks executed outcomes on all four panels.

[Restore](restore82.py) reopened the inherited EIGEN_BUDDY control81.holo
and checked 16 pages with 784 weight queries. First rankings used its
decoded counts from 2,048 prior training interventions. Replay verifies
byte equality to fit81.json and uses that copy. Restore took 51.70 s
and 511,872 KiB peak RSS. Scoring took 3.36 s and 24,576 KiB, audit
5.87 s and 23,836 KiB. This is software only.

From this directory with AGS Linux Python and Lean 4.35.0 run

    python -B restore82.py
    python -B run82.py check
    python -B audit82.py
    python -B certify82.py

OpenCode Go deepseek-v4.1-flash supplied three explorations, three drafts
and three independent reviews. A normalization disagreement prompted a
second calculation in the audit. Each lamp contributes two binary draws
and a scale of four, so the joint scale is sixteen. The audit reproduced
both expected sums. The matched null is an implementation check by
construction. The sparse stress arm tests misplaced trust in structure.
