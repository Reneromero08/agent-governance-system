# Can a counterexample revise what Compass trains itself to value?

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/030

[Prior reversal](return_lens.md) · [Objective](REFLEX_TEST.md) · [Competition](../../../../_research/gates/compass-counterfactual/030.plan.json) · [Capability](appeal_capability.plan.json)

## Prediction and information boundary

A ranking of earlier experiments by immediate gain can be contradicted
by their later necessity. On a successful eight-reply path, remove just
one reading and keep the others fixed. If another worker fits the rest,
this reading was necessary for that transcript. Equivalently at least one
rival differs on precisely that reading among the questions asked.
Verify the logical equivalence with FormalGen and Lean and reject a
changed claim. A different policy might still succeed. No credit from
unqueried readings, a hidden state, an alternative acquisition or a failed
diagnosis. Equal summaries can conceal different consequences, as in
[KBQA](../../../../_refactor/handoffs/KBQA-20261221235723.md) under
different assumptions.

Keep the 029 instrument, edit menu, chooser, features, tie breaks,
11/8 limits, world generator, negative channel control, update rule and
pinned warm Eigen. Use the companion identifiers with seeds 1000s+j,
zero based. Train on eight new 30-worker training machines then restore
the resulting packet independently for each family of 12 fresh machines.
Transfer only the utility vector and native weights. An evidence log
may retain the last revision but is never input to scoring.
At each edit use the utility as the SGD target clipped to [0,1].
Restore all weights through .holo after each edit. Round-trip all
boundary packets before the next machine. No scheduled solution stages.

## Learner

Start the utility at (1,0,0,0,0). Its arguments from each measured edit
are fraction of tied pairs split, fraction of nonsingleton blocks split,
fraction of unresolved workers in split blocks, fraction of unresolved
workers made unique and twice the minority fraction of the new column.
Use zero for zero denominators. Keep raw dot products for ranking.

After diagnosis, count successful paths needing each edit. Among ordered
edit pairs with different feature vectors, prefer the one with more such
paths. Search for the largest reversal under the current raw utility
(including ties). Break equal margins by larger credit difference then
lower preferred and lower disfavored acquisition indices. If present
project onto the hyperplane where this comparison has margin 1/8.
That is w' = w + (1/8 - w·d)d/(d·d) for preferred minus disfavored d.
One correction at most per machine. No extra labels or manual weights.
Use double precision in acquisition order. This enforces one local
comparison. It might undo previous ones or saturate the SGD target.

Train three independent streams with true assignment, no corrections
(fixed original pair reward), and credit rotated one edit left before
each revision. Independently replay true assignment on the normalized
complement channel. For transfer restart the source-trained true weights
on each machine, either with the source utility or with the original
utility. Both learn within the device only. Include uniform, shortest,
balanced rotation and fixed-lamp motion from 029. Also decode every
competitor's bank by direct balanced questioning. Live with balanced
decoding is descriptive, excluded as it has the same acquisition.

## Causal decisions and stop

On each live target after a within-family revision, fork its start,
undo only that most recent utility correction and rerun with the same
incoming Eigen weights. The first decision must match. Log action changes,
gains and harms for the next device only. No fork feeds the learner.
For each live device use 029 minimum edit distances and separate operand
and single SGD update knockouts with identical permissions, observed
history and remaining budget. Require both endpoints to have minimum
edit depth for their first witnesses and the child's split to disappear
after the operand cut. Bound the offline frontier at 100,000 words per
machine. No depth credit from missing evidence. Count devices with
a strict update-dependent edge separately. Do not turn inter-device
effects into extra within-device depth.

Use the [five independent rules](appeal_capability.plan.json) without
pooling, and the separate price plan. The price threshold is one identity
per device, feasible within the worker count. Source training is charged
in full to each using arm per family, once per stream. 022/027/028
initialization is common sunk work. Offline replay, causal forks and
proof checking are reported separately. One census only. Stop on broken
integrity, caps, exhausted census or failed frozen verdict. No reuse for
tuning. Record every device including degeneracies.
