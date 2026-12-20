# Reader 89 | Can an edit to learning survive a change of task?

FRAME: bridge
CONSTRUCTION INPUTS: public predictions and previous observations
VERIFICATION INPUTS: future labels and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B inward89.py check && python3 -B score89.py check && python3 -B audit89.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer a learner's own trust revision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim

Research-Gate: diagnostic both panels lost to fixed share

[Plan](../../../../../_research/gates/compass-semiosis/012.plan.json) · [Gate](../../../../../_research/gates/compass-semiosis/012.result.json) · [Edits](policy89.json) · [Stream scores](scores89.json)

One trial. Stop local tuning. Reader 88 supplies a learned graph on complete
restart docks. Each possible starting dock predicts a lamp after eight
switches. The learner sees the predictions, forecasts a probability, then
gets the noisy observation. The active dock can change. On transfer the
predictors are 32 oriented halfplanes instead of 20 starts. Only the trust
rule travels. Both changing panels share a .06 resampling probability and
.10 independent noise. This tests transfer across predictors under a shared
process. The stable panel removes resampling.

| Mean squared probability error, lower is better | Lamps | Planes | Stable planes |
|---|---:|---:|---:|
| Writes blocked | .247512 | .321087 | .112787 |
| First edit | .186966 | .273222 | .112189 |
| Final | .164911 | .197389 | .113474 |
| Rotated gradient | .167952 | .242965 | .112274 |
| Discount | .170483 | .185154 | .136477 |
| Fixed share | .158734 | .171840 | .114504 |
| Bayesian mixture | .161943 | .175846 | .109840 |

The final update beat its first edit on 120/128 and 128/128 changing
streams. It beat fixed share on 29 and 2. Stable cost rose .000687 from
blocked, inside the .005 tolerance. The learner accepted 12/24 edits.
Even rotating the gradient by one coordinate gave 10 accepted edits.
Vetting alone can rescue poor proposals. No evidence of a general advantage.

## Who changed what

We supplied seven features, the derivative, step schedule, scoring objective
and veto. The learner computed how future errors depended on its previous
updates, proposed new coefficients and installed only changes that helped
on the next disjoint source batch. This is a new Compass module around
Reader 88. It did not change the rule for proposing edits. Earlier
[delay edits](../learning_to_revise_strategy/REPORT.md) also showed why
a write alone proves little.

The plan froze at e8cbea8ed and policy at 2f0b5dff7. A literal digest
placeholder halted scoring before target generation. Only the digest was
corrected to match the committed policy. Exact replay and scalar checks
on shared inputs agreed on probabilities within 1e-11 for the four learned
or blocked arms and fixed share. Hard counts differ by up to ten at floating
point ties. The registered score uses probabilities. The derivative check
on a synthetic fixture differed by 7.1e-11 or less. Reversing predictors
changed forecasts by less than 2e-15. OpenCode Go DeepSeek Flash assisted
with controls, derivative and critique. Binary labels do not imply two
experts, so a reviewer simplification for two scores does not apply.

Each source learner used 768 streams of 96 outcomes and 1152 stream passes
including gradient and veto replays. Each nine-point simple grid used 6912
passes. The mixture maintains nine filters simultaneously. Shared public
lamp setup cost 359840 reset readings and 1055160 switches for source,
60400 and 178000 for target. Each target arm sees 12288 observations per
panel plus the supplied prediction rows. The learner keeps one score per
expert and seven coefficients, with seven extra tangents per score during
training. Verification runs separately. No time or hardware gain claimed.

## Two constraints uncovered after scoring

Independent 10% flips force any true probability into [.1,.9]. For Brier
loss the excess conditional risk over the true forecast is squared distance
to truth, at least squared distance to this interval. The final rule violated
the interval 4238, 6723 and 9309 times respectively. Mean lower bounds along
the observed histories are .000804, .002976 and .005478. These are expected
risk bounds, not an attribution of the entire measured gap.

All seven features have magnitude at most one. Centering cancels in a pair
of scores. Therefore one update can shrink a log odds gap by at most twice
the coefficient L1 norm, here 3.1112. The changing plane panel reached a gap
of 32.67. Even perfectly directed updates need at least eleven steps to
reverse that pair. By contrast redistributing .04 mass uniformly among n
experts bounds prior log odds by log(1+24n), or 6.65 for 32. The observed
maximum need not have involved the correct predictor. This is a capacity
limit, not a demonstrated cause of any particular miss.

A new mechanism would have to let the learner challenge its own confidence
representation. In a genuinely stable noiseless world a compulsory reset
could destroy useful certainty. Test discovery of when the bound applies
before crediting a universal rule.
