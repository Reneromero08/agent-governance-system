# Can the Compass learn how to ask from the outcome alone?

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_strategy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic preregistration of independent endpoints for compass-counterfactual/027

[Capability](strategy_capability.plan.json) · [Competition](../../../../_research/gates/compass-counterfactual/027.plan.json) · [Prior gate](protocol_questions.md)

## What is withheld

One frozen census, no pilot or best-seed selection. No Lab tables, archive
labels, teacher questions, search, entropy, split rankings, intermediate
rewards, tree, rollout comparison, or 026 fit in learner training. A
separate training process has only a random generator and a neural policy.
Seal all endpoints before opening the physical interface. The learner
must assign scores itself. We supply a generic optimizer, network,
simulator and decoder. This tests learning a question strategy. It does
not test invention of the optimizer or of the hypothesis space.

## Locked training

Five paired CPU fits from the companion seeds. PyTorch default linear
initialization after manual_seed(seed). Float32. For each fit clone the
initial weights. Use 512 batches of 96 new 8-row by 12-column tables
from a separate CPU generator seeded with seed+10000. Draw independent
uniform probabilities per episode and column, then Bernoulli entries.
Allow duplicate rows and constant columns. Uniform hidden row. Alternate
unit price with three credits (batch zero first) and independent
uniform fees 1 to 3 with five credits. Responses filter rows exactly.
Mask only already asked and unaffordable columns. Stop on unique row or
no affordable question. Batched padding has no policy gradient.
Reward one for ending unique, zero otherwise. No early selection.

Input per row and question is the raw answer coded as minus or plus one,
and the average of that row over the full menu as context. Shared affine
2 to 8 with tanh, mean over surviving rows, concatenate candidate fee/3
and remaining credits/6. Shared affine 10 to 24, tanh, affine 24 to 1.
No row IDs, column IDs or features computed by a question-selection
baseline. The architecture imposes exchangeability and allows dependence
on the distribution of answers. This is a substantive bias.

Sample softmax with shared independent Gumbel noise for the two arms.
Use the same actual tables, targets, initial weights, schedules and noise.
REINFORCE with batch-mean centered terminal reward times summed
log probabilities. Adam ascent, learning rate 0.01, betas 0.9 and 0.999,
epsilon 1e-8, no regularizers. Yoked control uses the live reward vector
rotated by one episode in each batch against its own action log
probabilities. Keep reward counts identical. Archive all batch outcomes
and action digests and all initial and final weights. No checkpoint
selection. PyTorch deterministic CPU execution on one thread for these
small matrices. Stop on nonfinite values or failed restoration.

## Transfer

After training, restore only the 025 source observations and packet
chain through the 026 input decoder. Construct the 26 distinct binary
columns using the 026 deduplication convention. No trained or compiled
026 policy. Give all arms the same 15 possible responses per column.
Target the full L2 equality partition. Keep the one-bit interface of
026, exact decoder, private local bindings and caller blindness to device
index, history across devices and timing. Each fit sees all 120 fresh
racks per family on both schedules, grouped in eight cycles of 15.
One schedule costs one per question with five credits, the other uses
fees sampled uniformly from 1 through 3 per column with six credits.
Fees are simulated access prices. No monetary interpretation.

Within a family, fit and cycle, use Python Random(1000*familySeed +
10*fitIndex + cycle), zero-based. Shuffle row indices then column indices,
draw 26 independent polarity bits then 26 fees, same across the full
cycle. Give the policy the resulting anonymous table. Decode polarity
consistently. Greedy maximum neural score at deployment, float64 rounded
to eight decimals for comparisons. Ties by shuffled position, fixed
within a cycle. Restore weights through a .holo packet. Reversing rows,
columns and opaque references with keys carried along must preserve
the normalized policy trace and prediction. No learning on deployments.

Only the exact matching decoder may identify the target. Refuse unless
exactly one possibility remains. A strategy can waste calls on redundant
questions. Repeat masking always applies. The same observed answers
filter decoder candidates for every arm.

## Decisions and controls

Compare to initial weights, yoked weights, live weights with all
fifteen rows always visible to the chooser, and a uniform random ordering
using the shuffled priority. Withholding feedback changes only the
chooser. Apply the frozen four-control floors on every family and both
schedules. Require a positive paired gap for at least four of five fits
against each control separately. Unit target exceeds 520, the fixed-list
ceiling from 026 scaled to five fits. Verify the same table geometry
before relying on it. Require at least 420 metered successes. The
absolute floors, minimum 60 paired wins net per control and negative
and integrity criteria do not reference price competitors.

Separately price the metered arm against the strongest of maximum
minority size, binary entropy per fee, and cheapest informative
question with maximum minority as tiebreaker. These rivals skip
constant questions and break residual ties by the same priority.
One comparison per question plus all local pilot costs. Allow the
rivals the archive and no training bill. Total 245,760 synthetic
episodes per training arm charged again per family and schedule, no
new physical calibration. Report training and deployment work, packet
size, CPU, peak memory and replay. The 12-diagnosis threshold is two
percentage points of 600. Failure or tie closes price independently.
No tuning after either verdict. Stop at 512 updates per fit, the frozen
census, integrity failure or cap. Replay only for verification.
