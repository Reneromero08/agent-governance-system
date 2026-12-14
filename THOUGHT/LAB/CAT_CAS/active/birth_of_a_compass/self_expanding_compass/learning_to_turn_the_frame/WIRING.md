# What breaks when the commanded motion is uncertain?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations

Use the same third reader without updates. Fix the three-cycle A
and observe one port. Every move named g can mean H g H⁻¹.
Allow any H commuting with A, identifying H with −H. Keep the
same H while moving the unknown frame M and the calibration
reference R. Every query begins anew at M or R, performs at
most four moves, observes once and undoes the sequence.

Compare three conditions. No reference. An independently fixed
identity reference. A reference R = H attached to the unknown
wiring. First identify exactly what the unknown sample can
reveal using the learned recurrence and recovered planners. Use
the entire current set of compatible frames and mechanisms.
Buy reference observations only if the answer is still ambiguous.
Use zero, one and up to four reference reads, with one move and
one undo charged separately per elementary step. Compare a fixed
ordering, greedy and exact search over the generated questions.
Conflicting possible answers require abstention. The primary
score is correct decisive trials with no false decisions at full
reference access. The budget for each sample plan is one initial
read plus its number of generated questions. The plans share
this budget and a separate allowance for reference reads.

Prediction from the experiment designer, before scoring. Sample
observations alone should determine Z = H⁻¹ M up to sign.
The reply after a nominal word W is the first row of

    (W Z)⁻¹ A (W Z).

This follows because H commutes with A. Observations on R = H
give the same Z = I for every candidate wiring. They should not
recover any extra distinctions. With R = I the reference instead
reveals H⁻¹ up to sign. The complete observations should then
suffice for all relative signs. The number of useful reference
reads and work of finding them are experimental questions.

This transfer tests whether a supplied intervention model and
an unchanged learned rule can discriminate these situations.
The experimenter provides the possible wirings, reference access,
the plan to separate sample from calibration and the stopping
rule. Do not supply Z, H or an answer to the policy. Compare
the learner's final sample classes to the formula only in
verification. Keep per-trial logs separate from fitting.

carrier: catalytic_tape
geometry: equal replies under reversible interventions and their surviving families
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
