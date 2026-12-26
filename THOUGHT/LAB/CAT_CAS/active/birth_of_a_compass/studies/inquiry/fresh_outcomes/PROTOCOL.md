# Can the Compass find a causal connection without replay?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fresh.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

[Independent routes](../independent_routes/README.md) could repeat a
frozen event under several commands. Remove that ability and the
one-error bound. Ask for the subset of three switches that reaches
one task output. Include the empty subset. Test whether a prediction
about a later intervention transfers to outcomes the learner never saw.

## Apparatus and scope

Use 1,624 fresh worlds at seeds 2410000 + 100*i, i from 0 to 1623.
Cross all 203 task partitions with all eight subsets exactly once by
taking i modulo 203 and i modulo 8. These are paired worlds across
conditions. Reuse the six-handle menu, two frozen forecasts after
6,000 honest episodes and the learner's first disputed handle. Count
failed fits as unresolved. The learner sees the three commands and a
single sign. It receives no state ID, true subset, horizon noise,
phase state, target labels, condition label or outcome of an unchosen
command.

Use a new four-step noisy future from the first endpoint of that
handle for every reading. The starting handle may recur. A realized
future is observed under just one command and is never available
again. Only the control registers are restored. Each switch that
reaches the task toggles its current reversal. Multiple toggles on
one bank cancel in pairs. Other switches act on decoy banks. The
response has the form

    y[t] = b[t] XOR parity(k AND x[t])

Here k is a stable subset and b[t] contains the fresh event, fixed
orientation and any time variation. The randomized designs draw x[t]
privately and uniformly from 0 through 7, independently of the current
untreated outcome and past. This tests contact under interventions.
It assumes access to the task during actuation. It makes no claim
about identifying arbitrary causality from passive observations.

## Conditions

- **Steady.** The private orientation stays fixed. Future noise is fresh.
- **Drifting.** An additional initially fair hidden sign flips with
  probability 1/16 between ticks. Individual output marginals are fair.
  The learner does not see when the sign changes.
- **Flat.** Replace that sign by an independent fair bit every tick.
  Measure how often the learner makes any identification. The stream
  has no distributional evidence for any subset.
- **Clock.** Disconnect the task. Add a time-only sign reversal equal
  to the parity of mask 5 on the tick index modulo eight, starting
  at zero. Compare fixed cycling in this same order against private
  randomization. The clock never consults the actual commands.
- **Redirected.** Disconnect the actual task. Show the learner a
  responsive decoy reached by mask 5. Compare to a separate stream
  from the real disconnected task and to a coupled twin where the
  responsive bank actually is the task. Verify exact equality of the
  decoy and twin evidence. If redirection is permitted, retain both
  explanations. Counting an apparent effect as genuine in this arm
  is a false claim of contact.

## Decision rule

Score all eight candidate subsets h using residuals

    z[t] = y[t] XOR parity(h AND x[t]).

For n readings let a and b count zeros and ones, and r count adjacent
equal residuals. Use the following likelihood ratios against fair
independent bits, with both equal to 1 before the first reading.

    level = (7^a + 7^b) / (2 * 4^n)
    memory = 3^r / 2^(n-1)      for n >= 1
    primary = (level + memory) / 2

The level rule allows either fixed sign. The memory rule predicts a
repeat with probability 3/4. Each new reading multiplies its score
using only the past. Keep the entire family until a score reaches 800.
Accept only a unique first crossing. On a simultaneous crossing or
budget exhaustion withhold. Compare the primary rule with each
component at the same threshold, commands and observations. Also
try the previous seven-command decoder once with seven new futures.
Distinguish an accepted empty subset from withholding.

Each reading costs one plus the number of toggles. Undoing a toggle
is included in its cost. For randomized and cycling streams start
a tick only if at least four units remain. Score 128 as primary and
256 and 512 as extensions of the same prefixes. Charge the old
seven-command schedule its known 16 units. Paired policy evaluations
can share a recorded stream. No learner can rewind it. The outcome
of interest is contact at this handle, separate from the prior
two-stage forecast problem.

## New-outcome test

After freezing the 128-unit decisions, evaluate the predicted change
of sign across 32 disjoint pairs of further fresh events with new
random commands in steady and drifting worlds. Predict a change
exactly when the identified subset sees different parity. Score calls
of nonempty subsets separately and compare with always predicting no
change on the identical pairs. Report the separate evaluation cost.
Do not feed evaluation data back into any decision.

## Predictions and checks

- Predict at least 85% correct identification across all steady worlds
  and at least 20% across drifting worlds at 128, rising to at least
  90% for drift at 512. Expect a gain of at least 20 percentage points
  over level alone with drift at 256. Report wrong, withheld, empty
  and nonempty decisions and time to decision.
- At each budget expect at most 1% wrong among all worlds in each
  primary condition. Expect at most 2% identification on flat streams.
  Report error among issued decisions too. For nonempty primary calls
  predict at least 67% sign-change accuracy on fresh pairs in each
  informative condition.
- At 128 expect fixed cycling to give false contact in at least 80%
  of clock worlds and randomization in at most 2%. Expect misplaced
  trust in the redirected receiver to give false contact in at least
  85%. Preserve both worlds in the shared-fault control.
- Verify the false-mask fair-bit identity, the finite-horizon crossing
  bound and the indistinguishability obstruction in Lean. Test integer
  decisions, prefix isolation, costs, restoration, independent replays
  and receipt consistency in FormalGen. Separate the mathematical
  bound from empirical rates and its assumptions from the nulls.

## Next step

carrier: catalytic_tape
geometry: surviving subsets under randomized interventions on fresh events
tape-native loop: borrow, toggle, read once, uncompute, restore, verify and predict
repro: python3 -B fresh.py --check
hardware dependency: none
