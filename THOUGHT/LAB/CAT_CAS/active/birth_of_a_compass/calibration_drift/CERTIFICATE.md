# Can a decision survive several changed detectors?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums

This calibration resolves a decision about an entire logical measurement.
The [single-change test](results.json) at `86cb0e39` got every planned
single fault right but 416/4095 pairs wrong. Keep that result. Now allow
any number of stable local permutations. Keep the reference preparation,
task and bit polarity fixed within each decision. Commands can change
together before a decision, and reset queries remain possible. No
new information enters the controller.

## Before measurement

After buying the original adaptive plan, enumerate the retained components
from the learned signed implications. A pivot is a retained answer that
can change alone while leaving the other retained answers feasible.
These are local alternatives every certificate must exclude. Verify
that the pivot values together specify the provisional answer uniquely
in every component.

* Boundary. Validate all pivot readings at the reference.
* Joint. Cover the same alternatives with validated readings. An already
  purchased detector needs one reference pulse. An unused detector needs
  both a task pulse and a reference pulse. Minimize the sum with ties
  favoring fewer new task purchases. Each output that differs on a
  neighboring row is a candidate check. Starting from the chosen verified
  outputs, propagate forced inputs backward through the actual learned
  truth tables. If any pivot lacks a proof, revert to Boundary.

Guard remains the baseline. On detecting an invalid anchor, replace it
by a locally found hit and invalidate its old task reading. If a validated
value disagrees with the provisional prediction, finish with the guarded
adaptive plan, reusing paid and valid evidence. No assumption that only
one command changed may enter the new policies.

Score both new policies on every original case and compare with Guard.
Include a fresh bank on the same twelve sums. For source i starting at
zero use seed 1281000 + 1000*i. Use seed offsets 10 and 11 for 32 random
integer and 32 random exponent profiles as before. Test each shift clean,
with two randomly changed live detectors, with eight and with all.
Draw nested sets by permuting every handle and choose a uniform new
command for each with offset 12. Use the same cases across methods.

Primary tests require correct logical predictions without withholding,
including on the previous failures, and fewer total pulses than Guard
on the clean fresh rows. Report costs separately under severe changes.
Log which plans attain the lower bound among **added validated readings
after the same paid path**, including the cost of new task readings. The
bound concerns a clean path with arbitrary simultaneous faults allowed.
It says nothing about unvalidated mixtures under a fault limit, a different
initial plan, setup or repair costs.

carrier: catalytic_tape
geometry: nested and composite predicates in anonymous panels
tape-native loop: borrow, disturb, extract, restore, predict, challenge, repair, replay
repro: python3 -B certify.py --check
hardware dependency: none
