# Can every wiring give the same action transcript?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

The [previous controller](../blind_deployment/README.md) at `afc52248`
left 218 of the 315 perfect eight-family wirings ambiguous at deployment.
It used at most eight reliable calibration answers, 28 single-use copies
and nine deployment replies with at most one faulty copy. It identified
the exact family and its private setting. This is a calibration study
with a readout at the end.

A replay before this test found three different counts among 3,488
clean runs on the 218 wirings. In 84 the transcript excluded at least
one otherwise possible clean wiring. In 20 it selected one clean wiring.
Only 18 selected a unique wiring when an inversion was allowed. A
preliminary restriction forbidding any question that could separate
a live setting's wirings failed on one representative of each ambiguous
endpoint type at nine replies. The new test must check negative claims
independently. No attempt to optimize the earlier calibration policy
for this requirement has been made.

## Comparisons

Keep the target, available questions and fault model fixed. Condition
on the exact answers from calibration. The unknown wiring is a member
of the resulting set. Charge only deployment replies for the comparisons
below. A transcript includes the questions, answers and stopping time.
Use deterministic policies and the same installed copy names on all
wirings at a given calibration endpoint.

1. **Clean equality.** For each target all remaining wirings must yield
   the same transcript when no error occurs. Every allowed inversion
   must still yield the correct target.
2. **Equality under faults.** Require the same transcript for the same
   target and each fixed choice of bad copy, including no fault, in
   every surviving wiring.
3. **Changing wiring.** Keep the target and installed copies fixed but
   allow a different surviving wiring on each reply, with one arbitrary
   inversion overall. Require a correct answer for all such sequences.
   Equality under faults should suffice. Test whether the converse
   holds at the same cost.

First score the original policies using fresh local alphabets. Then
keep the original calibration tree and try new policies and placements
at the same inventory. Test the nine-reply limit, then search for the
least sufficient depth or certify impossibility at any depth. Disclose
any unresolved interval. Finally allow changes to the calibration tree
within the eight-answer budget. Do not infer a universal loss from a
failure of a fixed calibration tree. The known nine-answer calibration
identifies every wiring and is a control.

Replay every constructive claim, including unused faults. For changing
wiring check all reachable paths by branching over all possible answers.
Check lower bounds independently. Separate observations made on the
previously measured panels from new conclusions and disclose any
additional follow-ups. Do not assume token labels or the wiring are
available to the controller.

carrier: catalytic_tape
geometry: equivalent observations, hidden wiring changes and fault-tolerant actions
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
