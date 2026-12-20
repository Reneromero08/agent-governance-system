# Reader 90 | When equal confidence hides different futures

FRAME: bridge
CONSTRUCTION INPUTS: terminal errors on forced histories and prior natural feedback
VERIFICATION INPUTS: future labels, hidden graph and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B states90.py check && python3 -B score90.py check && python3 -B audit90.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct predictive confidence states from erased feedback
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim

Research-Gate: diagnostic missed the cycle margin

[Plan](../../../../../_research/gates/compass-semiosis/013.plan.json) · [Gate](../../../../../_research/gates/compass-semiosis/013.result.json) · [Learned graphs](graphs90.json) · [All scores](scores90.json)

The plan froze at 7e1ded2c7 and all 72 graphs and scoring code at
0bd1f7b05 before natural test generation. One trial. Stop local tuning.

## What the old representation erased

From equal scores, unanimous predictors receive identical increments in
[Reader 89](inward89.py). Centering removes the whole increment for every
choice of the seven weights. By induction all such histories leave the same
scores. The old rule on a public consensus of zero predicts zero error.
Relabeling the consensus just changes which bit means failure.

We identified this counterexample and supplied the intervention interface,
error encoding, splitting algorithm, threshold and depth limits. The program
chooses the separating questions, number of states, transitions and rates
using observed terminal error counts only. It is a new module. Reader 89
did not diagnose its own code or author the learning algorithm. Each machine
gets a new graph, with no transfer of its parameters to other machines.

## A distinction that survives the audit

In machine 901000 let 1 mean wrong and 0 correct. Histories 001 and 010
have one error each and identical current error probability .07. The graph
places them in states 3 and 2 respectively (zero based). After either next
bit, the former has .07 risk and the latter .43. A state recording only the
true present probability cannot implement both updates. This concerns
literal probabilities, not arbitrary real-valued encodings.

The invariant is equality of conditional error probabilities after every
common continuation. This equivalence survives appending either outcome.
Conversely if a partition preserves today's rate and both successors stay
in corresponding classes, induction gives equality after every word.
This is the minimal deterministic predictive partition in these simulators.
The audit independently refined the hidden graphs and exhausted reachable
pairs of hidden and learned states. All 72 matched this partition up to
renaming, with each estimated rate nearest its correct level. Maximum
absolute error was .02547. The finite threshold and depth give no such
guarantee in general. Two processes identical through nine interventions
can first disagree on the tenth.

## Unforced streams

Each row covers 24 machines with 64 fresh 96-step streams each. Lower
Brier loss is better. The rival is selected per family from all registered
controls in hindsight.

| Family | New graph | Best rival | Rival | Wins / losses |
|---|---:|---:|---|---:|
| Four-state cycles | .091547 | .091680 | Count errors modulo four | 17 / 7 |
| Five-state permutations | .146237 | .169276 | Last six errors | 24 / 0 |
| Independent noise | .188455 | .188455 | Immediate question only | 0 / 0 |

Cycles gained .000133 against a required .002. Permutations gained
.023039. Blocking new memory and using the natural source mean gave
.108052 and .178049. Keeping only the immediate question gave .132346
and .209375. Shuffled interventions gave .155665 and .208274. Replacing
all labels from step 48 onward changed no forecasts through that step.
The scalar replay confirmed candidate and winning rival losses per machine.
Six cycles compressed to two classes, eighteen needed four. All permutation
machines needed five. All independent controls kept one.

## Costs and limits

The simulator lets us force the sensor's error history and independently
sample its next response. This is a strong capability. Actual sensors may
not allow it. All 1,023 words through length nine were supplied, costing
523,776 terminal draws and 4,195,328 equivalent forced steps per machine,
batched by binomial sampling. Construction uses 63 by 31 lookups and keeps
one rate and two successor IDs per state plus a current ID. Simple counters
and suffix tables used only 6,144 natural training outcomes per machine.
They had access to the same bank but did not exploit it. A cheap counter
nearly tied on cycles. No sample efficiency claim follows. Graphs were
tested on 6,144 more natural labels per machine. Source and test streams
share the same causal law, with independent draws. No claim about transfer
under changed laws or conflicting experts follows.

OpenCode Go DeepSeek Flash assisted with controls and critique. The exact
transition audit uses hidden information only after scoring. The next
question is whether the learner can request only the histories it needs
when it has no reset access and no supplied intervention bank.
