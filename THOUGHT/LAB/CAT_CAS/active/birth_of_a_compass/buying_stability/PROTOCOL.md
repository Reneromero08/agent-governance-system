# When should the Compass pay for a stable measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels

Local prospective plan. The [previous experiment](../checking_replay/README.md)
established a threshold of seven commands under arbitrary changes between
purchases. It also supplies the family of possible observations. Before
scoring we enumerated 8,571 unresolved families and 152 feasible
within-panel states for the new action rules.

## Access and economics

Start with a one-command probe. The reader can request a protected
seven-command measurement on any action at any time, including as its
first purchase. Protection expires at once. A panel permits at most one
short and one protected purchase per action, in that order if both are
used. The short purchase uses command 0, the protected one uses 1 to 7.
The map and origin change independently at every purchase. Return only
paid failures. Holding the panel costs nothing. Resetting requires a
nonempty purchase first.

Use the earlier 288-attempt cap. A protected purchase costs its seven
attempts plus a fee equal to seven more attempts. The fee affects
score separately from the physical cap. Each recommendation earns +1
if correct, −9 if wrong, zero if deferred. Subtract total price / 640.
The recommendation concerns a partner's menu of three actions, distinct
from the reader's measurement choice.

## Design and controls

Keep every population compatible with the purchased evidence. A decided
family has only one recommendation. Reuse the earlier criterion that a
third action is valuable exactly when each singleton profile occurs.
Design under the previous balanced panel law. At a reset weight the
remaining populations equally for planning. This is an approximation
after partial evidence. Evaluate the resulting policies on fixed hidden
populations.

* Adaptive can leave a panel with any evidence after a purchase. Plan
  one panel ahead with continuation costs by population. Start with a
  tree that establishes the transition of a fully understood panel,
  allowing a terminal answer or a repeat. Use it to value returning
  to the same family. Try a tree with early departures, compute its
  actual cost including self-loops, and keep it only for a strict
  uniform mean improvement and positive progress probability for
  every remaining population under both generators.
* Resolve requires the exact family transition on every panel. Finish
  requires the whole profile. Let both optimize purchase order and
  whether to probe before protecting. A separate control permits
  partial evidence but buys only protected readings.
* Compare with the previous seven-command policy, plus the simple
  rule that follows the same tree and screens each action with one
  command before paying for seven on a clean result.
* Test whether forgetting ambiguous panels damages the adaptive rule.
  Keep this as a diagnostic, including any resulting stalls at the cap.

## Frozen tests

Use all 70 populations with 64 fresh replicates each, random action
names and common potential outcomes within each comparison. First
generator samples the four profiles uniformly, with balanced middle
masks drawn afresh. Second generator samples profiles with a hidden
permutation of weights 1,1,2,3 fixed per run and uses only ordinary
two-failure weak actions. Their losing pairs can be independently
rewired. The transfer reader receives no new law or retraining.
Use NumPy default_rng seeds 6800000000 and 6900000000 respectively.
Use each seed plus one for the reversible tape, plus two for
10,000 paired percentile resamples of whole 70-population blocks.

Require no wrong decisions, at least 90% of useful upgrades recognized,
and a positive lower paired 95% interval for net gain against the
previous seven-command reader and Finish. Separately claim a benefit
for leaving panels partly understood only if the interval against
Resolve also clears zero. Apply these criteria separately to transfer.
Report price components, correct decisions, errors, abstentions and
the strong controls, even on failure. Audit physical observations,
evidence sufficiency, and the uncapped cost recurrence.

## Next step

carrier: catalytic_tape
geometry: supporting faces of the cube and their intersections over time
tape-native loop: borrow, measure, restore, retain the possible populations and choose the next purchase
repro: python3 -B run_stability.py check
hardware dependency: none
