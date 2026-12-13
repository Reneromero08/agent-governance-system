# Predicting the cost of nonlinear requests

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B pilot_effects.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks

Use the [development interactions](pilot.json) through 64 worlds.
For a world number w = x + 2^r y, predict the XOR difference to
its partner, or zero if there is none. Enumerate expressions with
leaves 0, 1, x, y and w, unary negation, complement and one-bit
shifts, and binary Boolean operations, addition and subtraction.
Arithmetic wraps at 2r bits. Retain all shortest programs through
three operations. Search used only the three small interaction
logs. The designer had inspected terminal pairs and suspected a
relation involving the lowest set bit before writing the search.
This is a model compression pilot with supplied primitives.

The [search](infer_rule.py) tested 535,925 expressions. Sixteen
shortest programs fit, each with three operators. Freeze the full
[version set](rule.json) before comparing its predictions on the
256 and 1,024 world trees. Those two trees were examined in the
previous study. This is a structural extrapolation check on known
procedures. New domains remain untested.

Predict unseen binary requests of the form h XOR f(w). Use the
original tree once per size to buy the bill for f = 0. Require
all retained programs to predict the same matching. Perform
no other measurement while selecting a change of coordinates.
Generate 32 new functions per size in each of three classes
from seed 917170000 + r. Use an AND of two independent affine
parities, three disjoint random pairs of independent parities
combined by XOR of their products, and uniformly drawn binary
tables. A parity basis is drawn anew per task. Apply each
individual addition of one basis vector to another, the identity
and a seeded random invertible map to both x and y. Choose the
least predicted cost with stable ties. Compare to identity and
the random map. Check every bill independently against the
inherited search. Report exact predictions, gains, losses and
cost of the model including its probes. Selection has the same
finite menu as an exhaustive direct control. It does not bound
all coordinate changes.

Keep this counterfactual test separate from physical deployment.
Do not promote the rule from these pilot scores. A future test
must require a cold-started learner to choose and store the
extension and exercise its actions under new hardware-independent
software tasks with verified replies.

carrier: catalytic_tape
geometry: differences between costs of hypothetical task assignments on the same unresolved world family
tape-native loop: compute counterfactual sums and reverse a borrowed parity register with a hash check
repro: python -B pilot_effects.py check
hardware dependency: none
