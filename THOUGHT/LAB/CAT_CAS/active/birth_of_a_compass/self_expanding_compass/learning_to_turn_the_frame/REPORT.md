# What one port can reveal

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations

**A single visible port suffices to recover all relative signs when
the probe moves at least one port and the observer can repeatedly
reorient the hidden frame by known signed permutations.** Even the
complete reply can leave opposite answers tied when the observer
can only reorient that reply. The distinction is which operation
is available between readings.

## An example you can run in seconds

Use the three-cycle probe (2, 3, 1, 4) from
[Neon's audit](../../neon_compass_aids/knowability_bridge/summary_facet_audit.py).
Ask whether the signs of the first two entries of the original
hidden frame agree. Run `python -B example.py`.

| Hidden frame | Answer | Full original reply | First port after a left swap of 3 and 4 |
| --- | --- | --- | ---: |
| (1, 2, −3, 4) | Yes | (2, −3, −1, 4) | 2 |
| (2, −3, 1, 4) | No | (2, −3, −1, 4) | 1 |

All 384 right changes leave the pair tied, including with all four
ports visible. A single left swap separates this particular pair.
The [replay](example.py) applies the same swap again and checks
that the initial frames return exactly.

Write the complete reply as R = M⁻¹ A M. Right multiplication
M ↦ M G changes it to G⁻¹ R G. An equality of R survives every
such change. Left multiplication M ↦ G M instead gives
M⁻¹ (G⁻¹ A G) M. That permits other effective probes from the
same conjugacy class. In this experiment the observer can change
the frame, read it and undo the change. This ability is supplied.

## What the reader learned

The [parent](../learning_to_bound_search/REPORT.md) could price
a decision tree and reduce its search. A longer search over
unchanged questions cannot distinguish states with identical
answers to every available question.

The [learning record](learning.holo) contains a pair on which
the parent fails. The learner simulated 6,710 output observations
on 32 anonymous machines of 5 to 9 states, using move sequences
of length zero through three. It tested 128 instructions varying
the initial bit, binary truth table and direction of the moves.
There were 3,072 pair and depth examples. One instruction
survived. Two states are distinguishable by depth d+1 if their
current outputs differ or some move takes them to a pair
distinguishable by depth d. The machine traced such a distinction
backward to three applications of move zero on seed 709002.
The inherited planner could then separate the pair in one
composed experiment.

The [third checkpoint](reader3.holo) stores the instruction in
a third group of 64 differential readings. The update used 384
gradient rows, protecting earlier instructions and restricting
writes to the same 1,536 input parameters. The [cold test](retention.holo)
kept all 1,325 archive readings and both prior groups of 64 within
3 × 10⁻¹². The maximum discrepancies were below 7 × 10⁻¹⁶ and
9 × 10⁻¹⁶ respectively. The preceding snapshot remains available
for rollback. The previous 157 challenges and all transfer tasks
stayed outside fitting.

I supplied the action model, simulation, grammar, fixed-point loop,
witness extraction, neural writer, prior planning objective and
the decision to run this experiment. The learner inferred the
local update, executed it on new systems and constructed separating
sequences. A direct partition update reproduced every layer.
This is evidence for transfer of a specific learned operation.
It leaves autonomous discovery of the intervention interface open.

## The two-port census

The [method](METHOD.md) and learner were committed at 964411b8.
The first transfer invocation selected an older module named
frames. The corrected import uses signed_views. The reader and
scoring conditions stayed fixed. The [census](transfer.holo)
covers 384 probes times 384 frames. For every probe the learner
started from its first two visible signed ports and used adjacent
swaps and a sign flip at port one. Independent enumeration over
the entire group agreed on every final partition.

| Available operations | Forced answers across 147,456 cases | Probes settling every frame | Forced answers on the example probe |
| --- | ---: | ---: | ---: |
| Original two-port view | 6,912 | 0 | 48/384 |
| Repeated right changes | 17,664 | 12 | 96/384 |
| Repeated left changes | 141,312 | 368 | 384/384 |

The truncated view violates the old tetrahedron inequality on
64 of 384 probes while preserving the old confidence support.
The example starts at (u,v,w) = (1,1/8,1/8). Right access
recovers the complete reply partition at (1,1/4,1/4). Left
access reaches (1,1,1) on that probe. Neither complete final
census has a violating probe. The [earlier result](../testing_the_second_question/REPORT.md)
concerns policies that retain full conjugate replies. This
test starts from truncated responses.

For the example probe, the reader constructed separating words
for 1,152 of 3,264 initially tied frame pairs under right changes
and 3,072 under left changes. The other pairs remain tied.
The [execution record](execution.holo) includes every plan.
Each controller received the original reading, then sought the
remaining observable class. The sign question was graded on
that class. A shorter sign-only policy may exist.

| Access and schedule | Reads including initial | Moves | Undo | Forced signs |
| --- | ---: | ---: | ---: | ---: |
| Right, breadth-first | 768 | 384 | 384 | 96 |
| Right, any of the three planners | 576 | 192 | 192 | 96 |
| Left, breadth-first | 1,792 | 1,600 | 1,600 | 384 |
| Left, any of the three planners | 960 | 640 | 640 | 384 |

The greedy, plain and revised planners tied on acquisition cost.
Their respective planning work was 216, 336 and 240 on the left.
Each of the 384 trials returned its correct class. The example
has 32 different terminal classes on the right and 192 on the left.
Verification of generated separating words used a separate 2,304
and 6,144 reads respectively. Every tested action sequence was
reversed and the frame hash checked. The evidence packets also
use the inherited catalytic XOR transfer and verify restoration.

## Prediction after the census

After observing the pattern at two ports I wrote the
[one-port argument and prediction](ONE_PORT.md) and committed
them with the test at 504cb34a before scoring one port. No further
fit occurred. In the [one-port census](one.holo) all 40 moving
three-port probes and 368 moving four-port probes recovered exactly
the pairs {M, −M}. Every relative sign is determined. For the
eight and sixteen diagonal probes respectively, the frame signs
cancel. They cannot answer the sign question.

This means **one visible port across repeated controlled readings**.
On four ports, 32 probes required a distinguishing word of length
four for some pairs. That length is the maximum number of moves
needed for one pairwise distinction. A policy for many alternatives
may need several readings.

[Lean](Views.lean) verified the equivalence of the recurrence
to a finite distinguishing word, and that a closed equal-output
relation certifies permanent aliases. [OnePort.lean](OnePort.lean)
verified the recovery step assuming the specified moved edges
and sign comparisons, and sign cancellation on diagonal probes.
[FormalGen](premises.holo) checked the locked statements and
rejected altered claims. An independent finite check instantiated
4,656 edges, 4,656 sign comparisons and 149,760 row calculations.
Its first attempt used a four-slot helper on three-port inputs.
The check now sizes the inverse to the actual dimension. The
general construction of these operations by conjugation is
written out in the mathematical argument. The kernel certifies
the conditional implications. The group construction, Python
and neural implementation remain outside that kernel check.

## Other transfers and the next limitation

On rings of 32, 64, 128 and 256 states the same instruction
reached shortest distinguishing lengths 7, 15, 31 and 63.
Of 43,280 unordered pairs, 43,040 yielded checked shortest
sequences. The remaining 240 pairs are matched positions
across identical copies. The learner correctly retained all of
them, including 128 on the largest ring.

On the 42 previously unfinished tables a retrospective test
with no interventions identified 17 aliased tables. The greedy
fallback produced legal trees on the other 25. None of those
25 attained the cheapest bill. The fallback was supplied.
The distinction between acting and proving optimality remains.

The next boundary is knowing the moves themselves. Give the
reader multiple plausible actuator maps consistent with the
same calibration record. Can it buy enough information to
distinguish an ineffective move from a useful one and avoid
claiming a repair when the maps disagree? Charge calibration
and reverse actions to the same budget. The [parallel drift
study](../../automorphic_instruments/one_digit/POSITION231.md)
provides a related test of which uncertainties are shared.

## Replay

Use the repository Python environment and Lean 4.35. The first
command checks the two-port test and the learned instruction
in fresh processes. The remaining commands check the extension.

```sh
python -B run.py check
python -B one_port.py check
python -B verify_one.py check
python -B example.py
```

carrier: catalytic_tape
geometry: equal replies under reversible interventions and their surviving families
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
