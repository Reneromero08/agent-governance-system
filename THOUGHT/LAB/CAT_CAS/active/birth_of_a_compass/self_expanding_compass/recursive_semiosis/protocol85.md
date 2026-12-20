# Reader 85 | Learn the link before deciding what to keep

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic single frozen trial
[Registration](../../../../../_research/gates/compass-semiosis/008.plan.json)

Two banks with 32 blocks each. In global block b (0..63) use grade80.scene
from 786000+12b. First four machines supply historical rows, eight source
and eight renamed, first 16 shuffled states without overlap. Next eight
machines test all 24 ordered source pairs from different groups in
{0,1}, {2,3}, {4,5}. No cross-machine accumulation after history.
Random(850000+b) shuffles six physical labels into later column order,
then draws the preferred role (target or guard) uniformly. Historical
goals are eight independent draws of an ordered within-group pair and
a later target label, with preferred role probability 7/8. No lamp
identities, block seeds or role parameters passed to the learner.

Find the maximum product assignment of later columns to old lamps.
For each paired column in each history machine sum over consistent
masks of size 1..4 the fair-table likelihood divided by the number
of masks of that size. Multiply across machines. Compare a maximum
agreement assignment matching each later row to the nearest source row
by Hamming distance (first tie), and maximum count of historical later
targets mapped into the corresponding old pair. Assignment ties choose
lexicographically smallest physical tuple. Predict the role with most
historical target matches after alignment, ties old target. No decoder
access to actual mapping. Reverse later labels on unique fits as a check.

Repeat Reader 83 first choices with six visible rows. At failure keep
one change bit for the predicted role. Also freeze controls for every
fixed partition (isolate 00,01 or 11), and no bit. Codes are chosen
before intervention and available to decoder without a per-trial tag.
Seal streams before new tasks. Keep controller and evaluation separate.

Use Reader 84 first disjoint destination at distance three in blocks
0..31, five otherwise. Draw role with the same bias and unrelated guard
uniformly via Random(100*seed+6*t+g) in that order. Reveal renamed row
and goal only. Apply fitted alignment, sum exact success masses over
failure patterns compatible with each bit, execute one flip (lowest tie).
Use lowest switch if all masses vanish. Same common failure eligibility
and source context for all. Include true-map and preferred-role reference
and full failure feedback with fitted map for interpretation only.
Report paired outcomes, mapping and role accuracy, unseen role accuracy,
and machine costs. No tuning on either panel.
Geometry: simultaneous relabeling preserves correspondence scores.
Tape-native loop: reopen precommitted memory before destination reveal.
Hardware dependency: none.
