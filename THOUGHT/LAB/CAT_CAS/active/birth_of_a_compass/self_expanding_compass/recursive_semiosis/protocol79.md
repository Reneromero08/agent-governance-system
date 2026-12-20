# Reader 79 | Withhold the relationship

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic frozen successor to Reader 78
Single trial. No fitting to outcomes. Stop on any gate failure.
[Registration](../../../../../_research/gates/compass-semiosis/002.plan.json).

Each seed creates six lamps over eight anonymous bits. Python Random with
seeds 791000..791031 (arbitrary) and 792000..792031 (interaction). For
each lamp draw width uniformly 1..4 or 2..4 respectively, sample positions
without replacement, then draw independent fair binary table entries or
parity with a random offset respectively. No resampling. Use randrange(2).
Shuffle 0..255 after drawing laws. First 16 states are calibration, next
176 are the query pool, last 64 form 32 consecutive test pairs. Disclose
test pairs only after acquisition. Extra stress bank 793000..793031 uses
iid full 256-entry tables with no position draws. Exclude from gate and
report harms. Include two indistinguishable completions with opposite answers.

Give no formulas, sparsity level, shared wiring, support sizes or seed to
the learner. Supply determinism and a simplicity preference. For every
lamp find all smallest column subsets consistent with every observed
answer. Allow missing rows either value. For each permitted calibration
state restrict those models by each feasible answer, take the worst
count of unanimously determined cube states for that lamp and sum over
lamps. Choose highest, ties first pool order. Buy all six readings once.
Refit from scratch including that row even if it breaks all earlier models.
Commit before revealing test outcomes. Select first lamp unanimously
separating the pair under all minima with a common polarity, else abstain.

Direct rival uses raw projection dictionaries and selects the row with
most ambiguous lamps. Compare consensus and first minimum by numeric mask
(abstain for missing entries), nearest Hamming with first tie and a greedy
binary tree per lamp minimizing weighted Gini, lowest bit on ties, all
with that same rival row. Score the strongest whole-bank policy. Controls
include erasing the answer, reversing initial rows, cycling training labels
one step while retaining real extra feedback. Count failed decisions and
coverage. Compare learned masks to true essential variables only in grading.
Count both starts as one decision. Report logical costs, setup, journal,
verification and wall time. No efficiency or population claim.
Geometry: projections consistent with observed disagreements.
Tape-native loop: write inferred supports, restore and reload before use.
Hardware dependency: none.
