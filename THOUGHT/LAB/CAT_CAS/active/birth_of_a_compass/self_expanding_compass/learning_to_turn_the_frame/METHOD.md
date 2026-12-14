# When is a missing distinction recoverable by turning the frame?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations

Start from the [second search edit](../learning_to_bound_search/REPORT.md)
at 293b2abb. Its failures included 17 cases with observational
aliases and 25 cases with feasible plans. Keep those 42 cases
for retrospective diagnosis only. No training on those records,
the 157 historic failures, any four-port inputs, or the challenge
below. The two-port finding in Neon's NEON-20261214035511 is
known, including the example (2,3,1,4) and the count 64/384.

## Learning

Train on small anonymous machines with one public output per
state and two or three reversible actions. Simulate every short
action sequence through length three. A returned observation
is only the unchanged output function evaluated after the moves.
Two states can be separated if a sequence makes their outputs
differ. Try to infer a finite recurrence that predicts this for
longer sequences without enumerating them. Supply binary truth
tables, a state-pair interpreter, repeated application to a fixed
point and a procedure for recovering a witness. Reject ambiguous
fits and require explicit checks before compiling a recurrence
as a partition update. Preserve both earlier neural instructions
and write the new one into the same inherited model.

## Transfer

With no further edits reproduce the passive two-port audit.
For every signed four-port probe a, hidden frame m and response
m⁻¹ a m keep only the first two signed ports. Compare two new
interfaces using adjacent swaps and a sign flip at the first port.
Right multiplication m ↦ m g reorients the reply. Left multiplication
m ↦ g m changes the effective probe. A measurement applies a
word, reads the two ports and undoes the word. This is a change of
access. The old passive experiment remains untouched.

Keep every final equivalence class. Check against independent
all-group calculations, including the possibility of permanent
aliases. Ask the sign question on the original frame only after
forming the partitions. Count forced decisions, ambiguity, rounds
and cells at equal access on all 384 probes. Test the maximum
useful length against short exhaustive controls. On the named
probe have the reader construct and execute distinguishing
words for newly separated pairs and use its previous adaptive
planner on residual classes. Charge acquisition and undo
separately from planning. Compare with a simple literal recurrence,
blind breadth-first words and passive observation. No claim about
a new physical sensor or unrestricted autonomous invention.

Repeat on unseen rings with two indistinguishable copies, up
to 256 states, where distant distinctions can require many more
than three changes. Check witnesses in a separate simulator.
For the saved 42 cases give the learner no interventions, group
complete public signatures, recover feasible policies where possible
and distinguish a witnessed alias from a search timeout.
Separate exact optimality from cheap feasible behavior.

carrier: catalytic_tape
geometry: equal replies under reversible interventions and their surviving families
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
