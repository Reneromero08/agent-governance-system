# Pay separately for learning the instrument

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an affordable question and certify it despite missing calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent finite calibration tasks plus a separate experimenter-supplied masking model

The [independent challenge](../../neon_compass_aids/blind_bridge_suite/suite.py)
is from Neon at 2c6c32ba. The public interface and prior aggregate
results are known. Test a new translation of its three public formats
into the [previous question solver](../distinguishing_the_wall/decision_span.py).
Keep task names, ground truth and observations out of the planner.
Seal choices before scoring them with the original verifier.
Compare to the reported best retrospective fixed schedule (9/18)
and exact public planner (18/18). Count certification on all 18
solvable tasks, false answers, abstentions on all six controls and
tape returns. The target is more than nine correct with no wrong
answers and all controls refused. No independent blind claim for the
designer of this new translation. No learning on final results.

## Rule

Normalize categorical replies to a bit for whether the candidate
worlds disagree. For spectra keep the column of model differences
and the constant gain column. Require a separation strictly above
four tolerances between the two differences. A single site cannot
cancel an unknown gain. Treat parity bits as free coordinates and
their triple sum as the target. In each case seek the smallest
subset that carries the linear target. Check parity under XOR.

## Separate masked test

Re-express the normalized tables in target-first coordinates.
For parity use a random invertible change of the five nuisance
columns and add nuisance directions into the target column.
These changes leave the observable parity invariant. Randomize
the order of the available probes. Use 32 presentations per task
with random.Random(731914 + presentation). These are repeated
measurements of 24 problems. Never count them as new independent tasks.

Hide every entry from the chooser. Reveal one requested coefficient
per calibration purchase, with a maximum price of the entire matrix.
This is an invented calibration interface. It is unavailable in
the original benchmark. It charges an exact scalar per cell, distinct
from the suite's budget for later physical probes. Assume no relations
between unobserved entries. Use XOR decoders up to the original
budget for binary coordinates. For real responses allow singleton
and pair difference decoders. Demand exact cancellation of nuisance
coefficients and disjoint error intervals on the signal coefficient.

Retain every decoder with a possible completion. Accept one only
if it works for all completions. Refuse the class only when none
remain. Compare buying entries for a surviving decoder with the
fewest gaps, scanning rows and scanning columns. Ties follow the
shuffled row indices, then ordinary column indices in signal-first
order within a decoder. Each method has the same stopping test and
cap. Check at half budget and full budget. Score total purchases,
uncertainty and errors, including refusals. No threshold tuned after
scoring. Check partial states independently on all 3 by 2 binary
tables, and require abstention on a missing nuisance column where
one completion hides the signal and another exposes it.

carrier: catalytic_tape
geometry: candidate decoders consistent with a partially revealed response matrix
tape-native loop: extract selected responses through the suite loan, store and uncompute the candidate record and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
