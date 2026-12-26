# Does knowing the price let the Compass act?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

The [one-bit test](../unknown_geometry/RELAY.md) at `25b8fcb4`
predicts the minimum installation bill and worst reply count from
unmatched local lists in a bounded domain. It leaves open the
implementation. This experiment fixes the shape and hides the
assignment of individually addressable families to its leaves.

## Interface

The controller has reliable access to each local frequency list and
can address a family's two private settings by its two local names.
Deployment must name the family and its private choice. There is no
public cross-family naming convention. A paid calibration test sends
either private setting of one selected family to another and receives
one bit about the receiving class size. No other information enters
through presentation or the sender's choice.

Calibration finishes before installing the copies. A deployment reply
may be any binary predicate of the local letter, including the private
names. A copy can be used only once per deployment. Guarantee the
answer against up to f inverted replies and all wirings still consistent
with calibration. Compare the following demands separately.

* Quote the bill for the fully informed minimum.
* Place that many copies so the resulting bank would be sufficient
  if an informed controller subsequently took over.
* Place and run a single valid policy without learning anything else
  about the wiring, apart from the actual deployment replies.
* When feasible, do this at the best informed reply depth too.

## Predictions before testing

Start with m known groups of four families under a fixed binary tree.
In each group hide one of the three partitions into two sibling pairs.
All four local lists agree inside a group. The installation theorem
gives (8f+6)m copies if informed. I predict the worst-case calibration
answers for the first three demands are 0, m and 2m respectively.
One reply can leave two compatible assignments that admit the same
placement. My proposed obstruction to acting is that an adversary
can make two private settings in different wirings mimic the same
outside behavior when both of their families lack extra copies.

With a budget k of calibration answers I predict the minimum worst-case
number of copies for actual recovery increases over the informed
minimum by max(0, m - floor(k/2)). Try to refute this including adaptive
policies, then give a general argument if it holds. Test fixed
constructions through f = 3 with anonymous letter names. Verify
deployments under every single faulty copy and no error for f = 1.
Distinguish fixed codes from shorter adaptive strategies.

## A second test without group labels

Give the Compass a perfect binary tree on eight families. All
315 labeled arrangements are possible. Remove even the group labels.
Determine the minimum worst-case calibration cost for placement and
for learning every pairing, and compare with identifying the whole
tree. Look for a robust policy at the fully informed price that
still leaves the wiring ambiguous. Measure actual reply depths
and compare with the informed optimum. Report intervals for
unresolved searches. Include lower-bound checks independent of the
constructor and corrupt examples. Keep calibration and deployment
costs separate throughout.

These are synthetic experiments on the catalytic tape. An arbitrary
family name can be retained across calls. This tests the effect of
known local settings and unknown routing. It assumes neither unknown
local alphabets at the time of a query nor noise during calibration.

carrier: catalytic_tape
geometry: unknown sibling assignments and binary replies under bounded errors
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
