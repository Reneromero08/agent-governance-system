# Can the observer reconstruct what went wrong from the readings alone?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes

Start at [reader 21](CLOSURE.md). Exclude the solved five-name
game, tree, code, bounds, stored trials, previous evaluations and
157 earlier failures from all fitting. The [fault experiment](FAULT.md)
was an analyst's upper and lower control. Use neither its solver nor
its proposed correction loop as training examples.

## First change

The observer takes fixed sets of distinct measurements of new
six-name devices, paying one bit at a time. The training input
contains only the questions and responses in temporal order.
Do not reveal the hidden support, its size, the stationary device,
the number of false readings, their positions or a corrected label.
The simulator enforces a stable hidden state per run. Each complete
transcript has its own latent state. The learner has to find a
witness of failure even after trying to replace the underlying
stationary sensor table.

I supply a finite grammar of deterministic machines on whether a
predicted reply differs from the observed bit. Allow up to three
live states, an absorbing rejection state and a truthful continuation
from every live state. Assume deleting errors cannot make an allowed
error pattern impossible. Ask which such machines explain all the
raw observations by at least one hidden world. Prefer smaller
languages, recording alternatives and testing whether there is a
least language by inclusion. Fit on the raw data before invoking
an independent verifier. Hold the calibration protocol fixed even
if the physical cause cannot be identified.

Use the result to generate corrections for the inherited reader,
then combine all possibilities with its learned compatibility
test. Keep the full ambiguity in the saved records. Require a
strict improvement over the previous model on explaining the new
observations, zero lost compatible worlds and agreement with a
literal enumerator on new development cases before a weight write.
Compare to simply accepting all answers and to a direct exact
control after selection. Test a second fault pattern separately
to see whether the same learning procedure can adapt again.

## Next change

A wider model alone is expected to leave too many possible answers.
Try to get the learner to diagnose a change in ambiguity and
search for a better way of spending its distinct questions. Use
only the reconstructed model and virtual development games for
that search. Compare at the same actual caps against a simple fixed
policy, the inherited policy, a strong analytic strategy and an
exact control where possible. Measure search and computation in
addition to paid questions. State exactly which parts of the
experiment and the update procedures were provided.

## Independent evaluation

Seal each accepted neural edit and the downstream tests before
scoring. Include unfamiliar sizes, fresh sequences, clean and
faulted cases, out-of-model controls and raw externally generated
panels. Withhold all future evaluations from development. Require
cold restart, earlier instructions, protected response checks,
rollback, metered restoration, independent empirical verification
and applicable Lean checks via FormalGen. Preserve negative
results. A change of decision procedure or an optimization alone
does not establish a new observation channel under section 18.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_reliability.py check
hardware dependency: none
