# Can the Compass learn what recovery costs in an unfamiliar geometry?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training

[The placement study](../task_equivalence/PLACEMENT.md) at `c7f14403`
started with 31 families, 15 quartets, one reference family and a known
address tree. Change the set of observers itself. Retain any nonempty
subset of the original families and the two corresponding settings at
each retained family. Give every setting its own required answer.
The query interface and single-use restriction are unchanged. At most
one arbitrary binary reply can be wrong during deployment.

## Predictions before the sweep

1. Calibration should reveal the inclusion structure of the subsets of
   columns distinguishing settings. It should also expose missing or
   collapsed levels. Learn the structure without a supplied tree,
   geometry labels, pivot numbers, precomputed templates or lookup
   tables of prices. Fail closed when the inferred structure does not
   reproduce the measured partitions.
2. For n families and f errors, I predict the smallest installed bank is
   n(2f+1)+c. Here c counts disjoint pairs of families that form a
   four-setting group indistinguishable everywhere else. Test whether
   extra installations become necessary along long unbalanced chains.
   Give a general construction or exhibit a counterexample.
3. For one error, measure the minimum worst number of replies on a
   smallest bank. Search for two panels with identical n, c and
   inventory but different reply costs. This part is exploratory.
   The old score against a unique unpaired family may be undefined.
   Use the volume lower bound, matched controls and geometric
   exclusions where necessary. A failed search is inconclusive.

## Evidence

Cover all distinct reduced binary shapes obtainable by retaining 1
through 31 of 32 positions in a height-five hierarchy. Permuting
children and suppressing unary branches are allowed when the induced
partitions coincide. The apparatus has 31 available pivots. Explain
why every proper shape fits. Count shapes and labeled panels separately.

Randomize token order, column order and local alphabets independently
with reproducible seeds starting at 2981000. Training is reliable.
Give the controller only the paid three-bit letters, family groupings
and the budget of faults. Reusing an archive must be explicit.
Test each positive tree on every token, on no error and all possible
single errors. Record inventory and depth separately. Independently
check lower bounds. If any optimum remains undecided, report the
interval and the number of such shapes. Include adversarial damage
to data and certificates and independent relabelings.

Use the existing pulse interface for calibration and selected
deployments, including the first pair of panels separating equal
inventories if one exists. Record measured paths separately from
arithmetic checks. Verify byte restoration. Distinguish general
arguments, kernel checks, finite computation and simulated pulses.
Do not infer unrestricted observer behavior from this family.

carrier: catalytic_tape
geometry: partitions learned from paid letters and decision trees under one fault
tape-native loop: borrow, disturb, extract, restore, learn, plan, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
