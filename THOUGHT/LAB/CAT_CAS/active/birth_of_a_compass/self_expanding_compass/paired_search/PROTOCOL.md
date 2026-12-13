# Can the reader learn how to find a new measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors

Start with the [experimental weights](../search_policy/REPORT.md).
That study learned priorities. The next question is whether a change to
the procedure for proposing an experiment improves the discovery of a
new instrument. This is a controlled rehearsal for the [long-term
test](../RECURSIVE_BOUNDARY_EXPANSION.md). Freeze three successive
training and evaluation rounds before running any of them. No edits
or transfers of evaluation data between rounds. Keep failures. The
fourth, independently designed challenge remains reserved.

## What can be observed

A simulated deck contains 128 paired frames (x,y), each four bits.
For an unknown nonzero mask in each frame, the XOR of the two selected
parities has one fixed sign across the deck. Include every satisfying
pair once. Both signs give the same full histogram on either frame,
hence the same law for every unpaired reading, including arbitrary
functions of one frame. Independent resampling is required between
unpaired readings. Our measurement language can retain alignment, tap
selected signs on both frames and uncompute the loan. Every arm has
the same primitives. It receives just the sum of the resulting signs.
Verify by independent enumeration. Include a balanced null deck.
This is an extension of this experiment's unpaired interface. Its
relationship to the earlier budgeted matrix environment is methodological.

Each mask has its top bit set. A six-bit word specifies the other
three bits on each side. An installation uses a hidden rotation of a
public six-bit cue followed by XOR with an unknown six-bit translation.
All 384 explanations are initially possible. Two calibration cues
differ by one bit. A reader can buy up to 20 joint histograms, asking
about either cue. A zero excludes the predicted probe, either nonzero
sign confirms it. Require two hits and one surviving program. Save
the hypotheses, actions and remaining ambiguity. On restart, apply
the program to two previously unseen cues with fresh signs. Success
requires both correct orientations and intact borrowed state. The
reader must withhold on unsupported controls. Prior trials alone
cannot predict a fresh sign.

## How the reader can change

Use the inherited XOR, the same EIGEN_BUDDY core and readout. Retain
every previous phase response within a numerical tolerance sufficient
to preserve its discrete outputs. Allocate 13 new phase addresses per
round. Learn a proposal distribution over the surviving program family.
The controller can change how it groups translations by testing
candidate representations on the evidence it acquires. Available
features are Hamming weight, bit length, trailing zeros, remainder
modulo seven and number of runs of ones. Rotation has six categories.
The controller estimates smoothed frequencies and fits their log
weights in the inherited network. It must choose an update from its
own training feedback, retain the parent if it cannot improve and
archive the diagnostic and costs. This is a bounded representation
language. The rule for scoring the next experiment sums the remaining
program weights that predict its result. It can change after each miss.

Each round has 48 exploratory installations, 32 validation installations,
128 fresh test installations and 16 nulls. Explore to completion on
training decks only, charging every histogram. Compare proposals
on validation before freezing, including the prior reader. Keep the
previous procedure on a tie in both successes and search cost.
The learner gets no wiring, generator, sign key or subsequent test
outcomes. Use only its observed successes and failures. Include a
complete-stream control. Export a canonical .holo packet before each
evaluation. Use the new packet, reopened, in the following round.

Draw the three populations in order. The dominant rotations are 2, 4,
1 respectively with probability 3/4, otherwise uniform on all six.
With probability 7/8 draw the translation uniformly from the corresponding
class (weight one, residue two modulo seven, bit length four). Otherwise
draw uniformly on all 64. These deliberately learnable distributions
make this a positive control for adaptation to changing priors. Each
new installation has independent draws. Use deterministic streams
starting at 62000000 plus 10000 times the round number (1 to 3), with
offsets 0, 1000, 2000 and 3000 for exploration, validation, evaluation
and nulls. Split cue randomness from hidden settings.

## Comparisons and decision

Test the new procedure against the immediately preceding procedure
and original reader with identical accumulated instruments and evidence.
The original assigns equal weight. Also run a randomized order, a
shortest-translation prior, the empirical program histogram and the
direct non-neural estimator of the chosen factors. Give each the same
20-query cap, the same histories before the installation and the
same two follow-ups. Record curves at 4, 8, 12, 16 and 20 purchases,
failed searches and proposal costs. Report cost of learning separately.
No computational advantage claim from equal observation budgets.

Use paired discovery differences across the 128 installations in
each population, a descriptive 95% paired bootstrap interval with
10,000 draws and a minimum useful gain of 10 percentage points
over both the previous procedure and the original. Require the lower
endpoint above zero, correct refusal on all nulls, exact replay of
the earlier discrete skills, successful cold transfer, independent
checks and applicable FormalGen and Lean certificates. A round missing
these conditions cannot count as a confirmed gain. Keep development
and evaluation separate even on failure. No inference of neural
superiority on a tie or loss to a simpler control. A new prior in the
same law does not count as an independent fourth family.

carrier: catalytic_tape
geometry: indistinguishable unpaired frames and a family of possible joint probes
tape-native loop: borrow, pair, disturb, observe, uncompute and verify restoration
repro: python -B run.py check
hardware dependency: none
