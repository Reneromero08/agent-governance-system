# Reader 83 | Choose an experiment for what failure can teach

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run83.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, select experiments by attainable repairs after failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic both panels stopped below the 39-repair margin

[Protocol](protocol83.md) · [Gate](../../../../../_research/gates/compass-semiosis/006.result.json) · [Counts](counts83.json) · [Decisions](traces83.json)

## One decision, before and after

On machine 782071, target 5 and guard 1, the best fixed pair was
switches 1 and 7. Before any test the Compass computed these probabilities
under the supplied sparse model.

| First switch | Works immediately | With best fixed backup | With adaptive backup |
|---|---:|---:|---:|
| 1 or 7 |19.24%|36.40%|36.65%|
| 6 |17.46%|35.26%|37.23%|

The Compass selected 6. It had already chosen switch 1 for no change,
4 for guard alone and 5 for both lamps changing. The sandbox flip
changed only the guard. After reset, switch 4 toggled the target and
preserved the guard. It was the only valid repair. Without the detail
the same first move led to switch 1. Starting with 1 led to 7.
Both alternatives failed. These indices are zero-based.

## What the comparison isolates

We supplied the prior from Reader 82, action grammar, objective and exact
lookahead. The Compass chose the test and its contingent repairs from
visible rows. Only the inherited reference used Reader 81 calibration.
There was no across-task learning. The planner evaluated eight first
switches and seven distinct alternatives analytically. It did not sample
their actual outcomes in advance.

Each structured panel used 256 fresh machines and 30 reset goals per
machine. Every policy paid for one sandbox test, then executed one
terminal switch per goal. A working first switch was repeated. All
adaptive policies could use both lamp readings. The endpoint rival
selected the best adaptive start among all switches in any optimal
fixed pair. The erased arm kept the candidate's first choice but saw
only success or failure. Signed comparisons count individual gains and
harms relative to each rival.

| Policy | Six visible rows | Twelve visible rows | Gains / harms at six | Gains / harms at twelve |
|---|---:|---:|---:|---:|
| Full plan |4213|5028|—|—|
| Best endpoint, adaptive |4217|5020|8 / 12|11 / 3|
| Greedy, adaptive |4195|5013|46 / 28|26 / 11|
| Inherited, adaptive |4033|4908|322 / 142|149 / 29|
| Best fixed pair |4161|4993|102 / 50|54 / 19|
| Failure detail erased |4152|4993|101 / 40|50 / 15|

The endpoint comparison yielded −4 and +8. Neither met 39. No promotion.
At symmetric stakes of ten and test cost one, full planning earned −220
and +16,080 credits (20 times successes less 11 times goals). The first
panel would have been better off skipping all actions under that utility.
Totals are paired observations on different seeds, with dependent goals
per machine. They establish no population effect.

## How often was failure decisive?

Strict cases sacrifice immediate probability and best fixed coverage
while exceeding every best-pair endpoint in expected adaptive success.
Among 121 and 131 strict choices, respectively 109 and 100 first tests
failed. Of these 209 failures, 98 ended in repair. Six succeeded where
both the endpoint and erased controls failed. Three failed where both
controls succeeded. These are descriptive subsets of the same experiment.

| Machine | Target | Guard | First | Failed by changing | Successful fallback |
|---|---:|---:|---:|---|---:|
|782071|5|1|6|guard|4|
|782246|2|4|3|guard|7|
|783120|0|2|0|both|2|
|783157|2|4|1|both|4|
|783240|1|5|3|both|7|
|783251|1|5|6|guard|0|

## The invariant

With deterministic resets, success with a fixed pair is the union of
the two success events. Reversing the pair preserves that union even
though it changes which failures are observed. Let B(a) be the best
fixed-pair probability starting with a, V(a) its adaptive probability
and D(a) = V(a) − B(a). To beat the best adaptive endpoint e, a must
satisfy exactly

    D(a) − D(e) > B(e) − B(a).

The extra value of responding to different failures must repay the
coverage lost by leaving the pair. [Lean](Choice.lean) checks the
arithmetic, including the required increase in expected rescues when
immediate success falls. The simulator and probability model remain
outside the proof.

Under the supplied prior the expected gain over fixed pairs was 52.58
and 28.37 repairs. Only 1.25 and 1.98 remained above the adaptive
endpoint. Thus the endpoint captured 97.6% and 93.0% of the predicted
improvement. On 1,920 independent full-mask goals the predicted adaptive
advantage was exactly zero. Greedy, fixed, endpoint and full planning
each scored 850. The null checks implementation under known independence.

## Evidence and replay

[Planner](reader83.py) · [Harness](run83.py) · [Audit](audit83.py)

Traces contain seed, target, guard, strict flag and the six policies in
table order. Each entry records first switch, pattern (twice the target
change plus guard change), final switch and outcome. The audit builds
joint masses from hypothetical row extensions, computes pair coverage
by inclusion-exclusion, checks the selected first moves except the
inherited reference, and verifies all realized branches and totals.

Use AGS Linux Python and Lean 4.35.0 in this directory.

    python -B restore82.py
    python -B run83.py check
    python -B audit83.py
    python -B certify83.py

EIGEN_BUDDY control81.holo supplied the reference counts, verified equal
to fit81.json. Reopening 16 pages took 784 weight queries, 43.77 s
and 510,024 KiB peak RSS. The reference inherited 2,048 training flips.
Joint scoring took 6.36 s and 34,596 KiB. Audit took 19.28 s and
34,236 KiB. These shared software costs do not establish a speed gain.

OpenCode Go deepseek-v4.1-flash supplied three explorations, three drafts
and three reviews. A reviewer questioned the arbitrary second index used
for marginalization. Summing its exhaustive outcomes removes that index.
The audit computed immediate probabilities directly. Another concern
was cost units. The ledger counts visible rows per machine (1,536 and
3,072 shared rows per panel) and purchases per policy (46,080 tests
and as many terminal actions across all six arms per structured panel).
The gate separates the strongest rival from the endpoint intervention
and floors only the latter signal at zero. Counts retain both directions.
