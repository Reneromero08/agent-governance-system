# Prediction and control without a shared training objective

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

[Independent instruments](../independent_instruments/README.md) gave
both observers a preference for persistence. Replace it with two
different empirical losses. P predicts the whole passive future from
one bit. C chooses a physical intervention for terminal reward. Test
whether they pick the same partition of current states and whether
each frozen bit works for the other task on new starting states.

## Designed dynamics

There are 16 physical states x. Encode four latent signs z by the
previous random invertible binary map with odd rows (linear case).
Flip signs independently each step with probabilities .04, .15, .27
and .40. P sees only passive episodes. In C's episodes, first leave
the state alone or reverse the signs of a specified subset, then let
the same noise process run. Score the fraction of signs matching a
fixed uniformly drawn four-sign goal. C sees only its chosen action
and scalar reward with the starting observations. Use randomized,
balanced exploration of both actions. Each episode has one decision.

Use horizons 1, 2, 4 and 8 with all four signs controllable. Repeat
horizon 4 with only the three faster signs controllable. Also shuffle
the action and reward records together against the starting views
on a copy of the ordinary horizon-4 task. Evaluate shuffled training
against the original physical objective.

Use 32 seeds 1210000+100*i for i=0..31. Keep the same world, goal,
sensor codes and starting split across paired conditions. Sample six
of the eight antipodal pairs uniformly without replacement for
training starts. Test on the remaining two pairs. A held-out state
can occur as a passive future. Its starting sensor vectors are
withheld from fitting and from all task decoders.

## What the learners receive

P has eight anonymous binary taps, mixed with four borrowed bits
as in the prior study. Each target is the complete future sign
vector in independently permuted coordinates with fixed random
polarities. P learns repeat-invariant parity checks, considers each
nonconstant parity of the stable code, and fits the two conditional
mean vectors. Choose the lowest empirical squared error. Break ties
by local coefficient order. No action, goal, rate or reward enters P.

C has eight real numbers, dense mixtures of four current latent
signs and four borrowed signs. This change from the old state
indicator sensor allows extrapolation to unseen starting states.
Remove repeat differences by projection. Fit the signed action
advantage by linear least squares from randomized outcomes and
choose the action with the higher estimated value. C gets no passive
future vectors, transition labels or bit from P.

Give each observer 6,000 episodes independently shuffled and stratified
over training starts. Independently simulate every drift step. Give two
sensor views of each start with distinct loans from the same five-value
design as the previous study. No aligned rows, shared objective labels,
or common search routine. The training algorithms and representations
are supplied. Freeze encoders and native outputs before evaluation.

## Measurement and predictions

1. Score one reading on every state and every starting loan including
   the eleven withheld loans. Require stability over loans. Compare
   state partitions up to a single global bit reversal, normalized on
   training states, and require both to separate opposite states.
   Report training-start and all-state agreement separately and count
   disagreements on novel starts without refitting the polarity.
2. For each task separately, give a fresh 1,200 episodes on training
   starts to an output decoder for each frozen bit. Use two conditional
   mean forecasts for prediction and the preferred action per bit for
   control, based on randomized reward contrast. No encoder updates.
   Only the evaluator can run the donor sensor on recipient episodes.
   Score exact expected normalized squared error (zero forecast gives 1)
   and reward (best constant action gives .5) on the four held-out
   starts. Report native deployment as well as self and crossed decoders.
   Also report the cost and utility of swapping the bit. Do not count a
   transferred policy as a new independent discovery.
3. Compute the full population optimum independently. Enumerate every
   nonconstant one-bit partition for prediction and all 16 goals and
   15 nonempty actuator subsets for control at each horizon. Check the
   best control policy directly from expected action values. Count
   agreement including both output polarities. The design expectation
   is that the largest passive correlation dominates the summed other
   correlations from step 2 onward for full actuation. Predict zero
   population agreement at step 1 and complete agreement for full
   actuation at 2, 4 and 8. Predict failure with the slow mode disabled.
4. At finite sample predict at most two agreements at step 1 and at
   least 30 at step 4 under full actuation. Predict at most two with
   the slow mode disabled and at most eight after shuffling. Report
   steps 2 and 8 irrespective of result. Predict identical transfer
   performance with self and crossed decoders for matched partitions
   on the same calibration data. Track values even when below baseline.
5. Stress test at step 4 using all eight even latent parity starts
   for training, then add one randomly chosen opposite pair of odd
   parity starts. Keep episode counts fixed. Use the same six remaining
   odd starts for the paired task comparison and score all 16 states
   for partition identity. Two complementary parity masks are identical
   on the even starts and opposite on the odd starts. Predict at least
   30 training agreements but fewer than 26 full agreements in the
   ambiguous case and at least 30 full agreements after adding the pair.
   Check the resulting sign reversal and prediction loss on new starts.

Check the relevant algebra in Lean, replay the results and connect the
evidence in FormalGen. These tests concern simulated finite processes
and distinguishable state classes. The noisy environment is sampled
in software. The reversible tape audit covers sensor acquisition.

## Next step

carrier: catalytic_tape
geometry: forecasts, action partitions and equivalence on held-out states
tape-native loop: borrow, disturb, sense, uncompute, restore, verify and fit
repro: python3 -B run.py --check
hardware dependency: none
