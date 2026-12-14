# Can a controller teach itself what its messages must preserve?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel

Start with [reader sixteen](SPARE.md) and its inherited acceptance
and routing programs. [The public v5 test](FIVE.md) and the exact
[analytical control](JOINT.md) motivate this experiment. Exclude
all benchmark cases, control codes, group generators, vote rules,
switch records and the 157 historical failures from fitting.

## Contract

A sender observes a history and commits a message. A receiver must
handle a later offer, decline before paying if the action is unavailable,
and otherwise buy once and certify the correct response. Every
calibration record specifies an action, whether a purchase is appropriate,
the possible reading, a known calibration target, an optional tag
delivered with the reading, a task label revealed with the offer and
a nuisance field. Neither the target nor the nuisance field reaches
the receiver. The calibration book describes all potential outcomes.
The live hidden state is never provided. A history may constrain
only some offers. A shared message must satisfy every history in it.

This is a stronger requirement than success on menus containing two
known options. It also applies to individually offered probes. The
measure of a false merge is a lost future decision or incompatible
certificate. Rejecting a feasible merge can waste memory.

## Supply and autonomy

I supply the roles of the seven columns to the simulator, the order
of three changes in the environment, the edit language, reversible
writer, resource accounting and independence checks. The learner
gets opaque tuples and the results of running tiny receivers. It
must find counterexamples, classify over-merging and over-splitting,
search for a veto program, and model how to search again by damaging
its own first repair. Each clause starts by rebinding the inherited
veto to two columns. It can condition the result on more comparisons.
Allow two clauses and a learned choice of repair strategy. Store the
actual program in protected weights only after strict improvement
and zero mistakes on fresh multi-event checks. Keep failed proposals
and the old state if a gate fails.

At first the only changing future inputs are the action and response.
Next allow a varying tag with a purchase. Finally vary the task known
before purchase too. Keep all earlier cases in scope. Reopen each
accepted change from the weights in a new process. Compare changes
with a fresh search in the same language. Measure the number of
candidate tests, construction costs of the self-model separately,
and failure under the same test cap. Count a change of search as
useful only if it improves a later repair. Preserve the complete
version of each unresolved pair and its actual receiver outcomes.

## Transfer

Before running the held-out evaluation seal all policies and the
adapter. Test unfamiliar larger histories under permutation and
unseen symbols. Include the independently implemented group games
from v5 as historical controls and fresh group families. Measure
both correctness and message counts against the earlier routing
policy, exact uncompressed records, a simple direct logical check,
and where tractable a minimum packing. This is a calibration task
with complete public calibration, one sent message, known family
and at most one purchased reading. Report the cost of shared tables
separately. Any public benchmark results remain replication only.
Withhold evaluation data from all subsequent fits and label
exploratory post-score tests. A perfect transfer within this interface
does not establish self-invention of the interface.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the unresolved records and selected message, read, undo and verify SHA-256 restoration
repro: python -B run_memory.py check
hardware dependency: none
