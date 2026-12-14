# Can the Compass learn which relation is worth testing?

FRAME: bridge
CONSTRUCTION INPUTS: binary shift kernels on two through four inputs, membership tests and practice rejections
VERIFICATION INPUTS: frozen five-input transfers, cycle spaces and modular zero sums
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws

Each available experiment exposes generators of a family of relations.
A sequence of allowed operations proposes a relation to test. A positive
check supplies a certified class of obstructions. Only checked classes
can exclude future candidates. A negative prediction can miss evidence.

Fit the screen and search order on binary shifts of widths 2, 3 and 4.
Reward early rejection of later maps from separate practice samples.
Install the program in a reversible child of Reader 36, verify the read
from its weights, then commit the training code and weights before
scoring at width 5 or on either other law. No frozen run may see answer
tables, precomputed exclusions, earlier ten-bit columns or test labels
as training data. The separate construction test may explicitly lift
the earlier verified four-input kernel. Report this dependency.

Compare the policy with the same kernel stream in direct order with
no learned screen. Also try a fixed breadth-first pass, removing the
screen, removing the learned ordering, and forbidding compositions.
Charge for operations including screening, opening, composition and
certificate checks. Use the same budget per panel in all arms. Measure
actual evaluations and publish the work breakdown. A unit of abstract
work is not a timing claim. A full scan gives the accessible ceiling.
Report incorrect exclusions and missed coverage separately. Use 32
independent panels per unseen family, each with eight experiments and
48 fresh maps to reject. Report paired differences, including ties.

The two other laws are simple cycles in even edge sets and minimal
zero sums in modular arithmetic. Keep the supplied primitives, the
learned combinations, and the independent checks distinct. A successful
five-input construction needs actual Boolean readouts and restoration.
A failed search cannot rule out such a construction.

## Scoring frozen after practice

Seeds 3700100 + 100m + i for i from 0 to 9 are practice. Score the
untouched shift5, graph and modular panels with seeds 375000, 376000,
377000 plus i from 0 to 31. Each panel starts empty. At budgets 64,
256 and 1024 take the number of test candidates excluded by a certified
class. Sum those three numbers for the primary comparison of learned
against direct. Break training ties by total work and then program bytes.
Report all three checkpoints and cost separately. Classes are support
size on binary and graph relations. Modular classes require the full
nonzero multiset up to multiplication by a unit. Exhaustive means all
offered subset combinations, including on nonbinary tasks.

Charge one per selection, generator opened, seed, group composition,
index operation and addition in the subset verifier. A screen pays
three for two scalar features and a comparison. This abstracts over
differences in feature and indexing cost. Separate the primary frozen
program from active elimination among its tied rules, charging the
latter for all surviving screens. It may discard a rule on a checked
disagreement inside a panel. No update carries to a different test panel.
The separate demonstration of choosing a distinguishing experiment is
exploratory and cannot supply any test answers to the scored procedure.

Training exposed five tied screens. A pilot on practice compared orders
before extending the search to include the five composition schedules.
Those five options are all subsets, seeds, pairs, running sums and
seeds followed by all remaining subsets. The input operations and
grammar are supplied. Judge learned utility against simple baselines.

carrier: catalytic_tape
geometry: families of joint relations, quotiented by verified equivalences
tape-native loop: borrow a register, apply a proposed move, read, undo and compare bytes
repro: python -B run.py check
hardware dependency: none
