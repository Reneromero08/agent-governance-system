# Can the Compass learn which experiment will change its next decision?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data

Start with the [search packet](../self_challenge/strategy.holo) at
`d552d98d`. Keep all prior evaluations, their perturbations and the
157 known failures outside development. Use only the training records.
Count correct complete deployments on future menus. Finding another
example of a known error earns no reward in this study.

## Evidence and supplied machinery

Reconstruct the original family and replay the 16 archived training
pools. Measure the effects of the old choices on the surviving rules.
If a later refutation repeats an already explained error and a
different trial could have removed another rule, search for a better
policy. Give every arm the full archive, including the outcomes it
paid for but ignored. The original 309 rules leave 69 after the
selected probes and 57 with all available training evidence.

Every episode starts from this same evidence. On each of three rounds
give the reader eight public catalogues. It may try both inherited
planners on one. Intersect the live family with the rules that picked
a working planner. Keep it unchanged if both planners fail or both
succeed. If the intersection vanishes, an enabled expansion step
searches a second language for rules compatible with **all** evidence,
including the current trial. Otherwise retain an empty family and
abstain. Retain the failed family, evidence and transition in the log.

The second language compares two expressions built from counts
A, B and C. These count separated row pairs, pairs with equal context
and pairs with equal context and answer. Form every linear combination
with coefficients in {-1,0,1}. Evaluate it on the original counts
before a split, the best single reading or the best pair. Compare
two of these 81 expressions by less than, equality or greater than.
Allow either assignment of planners to the two outcomes. This gives
19,440 expressions before using evidence. I supplied the comparisons,
exhaustion trigger and representation. The analytic control was known
before design. Do not supply its output to the search.

## Pilot and scope

The [generator](trial_worlds.py) uses a private context, two bits of
answer with a random renaming, and several copies per answer. A second
bit may be replaced with the first in some contexts, or permuted
between copies within a context. Both preserve balanced single answers.
Context-dependent sign changes on the first bit made almost all
pilot menus unsolvable at scale. Preserve a common first orientation
in the primary study. Keep scrambled versions for controls.

At seeds 816020000 to 816020015 with six contexts, two of sixteen
row interventions defeated all 57 rules. At 24 contexts five did.
The new language left six after archive replay and three after a
row example in the pilot at 816030000. No pilot will enter fitting.
These are finite experiments on controller changes. The public
partition data suffice to implement the analytic control directly.

## What the learner chooses

Compare signed one- and two-feature rankings using the ten existing
features plus the minima and maxima of A, B and C separately over
single and joint questions. Allow each program to count votes for
challenge selection either from the initial family or the live family,
and to enable or disable expansion. All programs must retain evidence
when making final decisions. Release only a unanimous choice from a
nonempty family. Score each strategy by the number of fresh downstream
tasks it completes after three probes, then fewer failed releases,
shorter ranking and stable order. The learner cannot see those
downstream tasks when selecting probes. Use labels from development
episodes only to choose and validate the strategy. Write the program
into an additional phase readout of inherited EIGEN_BUDDY weights if
it strictly improves on the archived policy with expansion rights
on validation without increasing failed releases. Otherwise keep the
candidate separate for diagnosis. Preserve the parent and check
rollback, prior native instructions and earlier deployments.

## Locked comparisons

Use episode base seeds 817000000 for 16 training episodes and
817100000 for 12 validation episodes. Alternate four and eight
contexts. For transfer use 64 independent episodes at each of 8, 16
and 32 contexts from 818000000, 819000000 and 820000000 respectively.
Add 100 times the zero-based episode number. Round menus use offsets
0 through 23 in order with the generator's random styles, three copies
per answer. After three trials score separate context, row, mixed and
paired menus at offsets 40 through 43 in that order. Use three copies
in development and **four** in transfer. Test controls at offsets 70
and 71 with three copies, incomplete and scrambled row respectively.
Verify actual feasibility and report correct refusals separately.
No labels of styles, solved bits or tree outcomes reach the selector.
Freeze policy before transfer. Seal the selected histories and future
choices before evaluating future outcomes from a cold process.

Compare the learned strategy, its selection with history switched off,
its expansion switched off, the inherited fixed ranking on all 309
original votes with the same 57-rule decision start and expansion,
first option, largest live minority, immediate second language and
the direct fixed-pair control. Also report the original guard, a fixed
57-rule vote, full information after all 24 trials and exact feasibility.
Charge training, selection and tape use separately. Failure to release
counts against completion on every primary device. Compare by episode
with 10,000 paired bootstrap draws seeded by 821000000 plus level.
Require at least a ten point gain over both inherited and first-option
selection and positive lower 95 percent endpoints at every size,
no failed primary releases and intact retention. A simpler method
matching or beating the learned one must be reported. Independent
tree reconstruction, outcome rechecks, restoration, FormalGen and
Lean are required. Preserve negative results and continue.

carrier: catalytic_tape
geometry: live families of admissible comparisons, their exhaustion and reconstruction
tape-native loop: borrow dirty signs, read, invert and verify all restored loans
repro: python -B run.py check
hardware dependency: none
