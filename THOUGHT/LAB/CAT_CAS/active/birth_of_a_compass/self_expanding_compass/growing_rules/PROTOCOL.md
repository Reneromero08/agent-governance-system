# Can the reader detect that it needs a different kind of rule?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue

Start from [shared.holo](../shared_measurements/shared.holo) with the
[third acquisition policy](../learning_to_inquire/reader3.holo).
Preserve all old programs. The [previous stress test](../replacement/REPORT.md)
showed exhausted search on 157 devices and motivated this experiment.
The previous scores, seeds, programs found in hindsight and failure
indices are excluded from training.

## What is supplied

A public calibration contains every possible state with its later
context and action, the allowed measurements and prices. An actual
state is hidden during use. Retain the original phase decks, signed
products, public code for compiling a catalogue, active decision rule,
cost limit of two per path, and commitment before cold deployment.

The two available composition operations are ordered products of
scores and ordered products of measurements. A score tuple compares
the first coordinate, then the next only on ties. A measurement tuple
asks two affordable questions and considers their joint partition.
The two actual measurements still cost two readings and must be
executed individually. A joint question cannot use a future reply to
choose its second component. The ordinary one-question options remain.
The same three counts and price powers apply on either type of partition.
This adds a way to express policies. No new physical input is available.

## What the reader must decide

Run two updates without changing the code or giving advice between
them. The learner receives catalogues without population labels.
Always run the current policy first. If an installation fails, look
for a witness where **all 108** inherited scalar policies fail with the
original order. Preserve the failed branch and public catalogue,
all tested decisions and their cost. On the second pass also check the
inherited composite. If nothing fails, make no change.

On a witness, check whether all legal choices have identical old
profiles. If so, a lexicographic combination of those profiles has
the same tie. Discard that route with a certificate when the first
choice has no valid continuation. Otherwise try putting individual
scores ahead of the current score order. For an unresolved failure
allow pairs of readings and search by modifying the active priority
tuple or reverting to an individual score. Proposal order uses the
inherited EIGEN_BUDDY responses. These construction operations,
diagnostic and acceptance test are supplied. No successful rule,
preferred measurement or oracle action enters fitting. The learner
selects the expression, whether to change representation, and whether
to update its own parameters.

Evaluate proposed changes on 24 fresh development worlds at each
step. Keep improving training coverage until complete or exhausted.
Break ties by first proposal. Predict a strict improvement on the new
population. Check it on 32 different validation worlds and require
no loss on the earlier validation set. Retain rejected proposals and
any veto. Check that the altered parameters still express every
earlier program, including the shared transmission rule. Do not advance
a rejected candidate. Reopen each update in a fresh process. Use
FormalGen and Lean on the applicable invariants and check the empirical
link independently.

## Populations and tests

Use the six-replacement generator from [worlds.py](../replacement/worlds.py)
first. Its earlier frozen policy scored 48/128. Next use two private
contexts and four names defined by two bits. Two readings return one
bit each. A third reading returns a different one of those bits per
context. Randomize names, rows, signs, masks and question order.
Uniform counts make all individual scores identical at the root.
In one third of permutations the mixed question comes first and
neither other question can finish all contexts after it. Also test
scale on six contexts with ten mixed questions. All mixed questions
share the first context's bit and use the other bit at least once.
Each context has four names with three copies each. The scale sample
is excluded from both updates.

Use seeds 721000000 + 100000 times population number (1, 2 or 3)
plus offsets 0 for fitting, 10000 for validation and 20000 for cold
testing. Count 128 fresh installations per test. Include 16 each
from the original third population's impossible, already settled
and familiar controls with seeds 722000000 + 1000 times zero-based
control index. Include a diagnostic adaptive family (4) with a
first bit and two questions each revealing the second bit on just
one branch. These 128 fresh worlds test the limits of committing
two readings together. Keep diagnostics out of the primary claim.

Both primary comparisons switch only the selected program in the
same final packet. All arms can use the same sensors, evidence,
two readings and one greedy tree. Charge planning work separately,
including joint partitions, training, failures and replay. Compare
against the original scalar, a reset learner with the same operations
and evidence, the earlier exploratory wider coefficient control, a
simple fixed pair strategy, randomized choices and exact feasibility.
Measure the per-device ceiling of the 108 single rules. Verify every
successful installation on all private states and four follow-ups
with the independent spectrum and loan checks. Record a failed case
when any path fails. Require a minimum ten percentage point gain on
each primary comparison, lower paired 95% percentile endpoint above
zero (10,000 draws, seed 133700 + 300 + population), and all controls
correct for the active reader. Report all outcomes even if the
threshold fails. No inference of a new sensor from a better search.

carrier: catalytic_tape
geometry: families of indistinguishable state partitions and their ordered products
tape-native loop: borrow, read each signed product, undo and verify the loan
repro: python -B run.py check
hardware dependency: none
