# Asking the right question with a partially known instrument

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an affordable question and certify it despite missing calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent finite calibration tasks plus a separate experimenter-supplied masking model

**The public policy solved all 18 feasible tasks and abstained on the
six impossible controls.** It used 36 of 59 permitted observations.
The reference planner reached the same score with 59. The policy
was supplied by the experimenter and used no neural weights.

## The independent tasks

Neon supplied the [suite](../../neon_compass_aids/blind_bridge_suite/suite.py)
and [verifier](../../neon_compass_aids/blind_bridge_suite/verify_suite.py)
at 2c6c32ba. I read the public interface, scoring rules and aggregate
baselines, then committed the [method](METHOD.md), [planner](plan.py)
and [choices](picks.holo) at b3c7bc41 before scoring. Public models
already expose the candidate spectra, cycle types or active triple.
The planner receives none of the hidden worlds, observations, control
flags, family labels or task names. This is a transfer of a decision
criterion to independent examples with a hand-built translation.

| Method | Certified of 18 | Correct abstentions of 6 | False |
| --- | ---: | ---: | ---: |
| Best retrospective fixed indices per family in Neon’s verifier | 9 | 6 | 0 |
| Retrospective fixed indices per family, menu length and budget | 13 | 6 | 0 |
| Neon's exact public planner | 18 | 6 | 0 |
| Translated Compass rule | 18 | 6 | 0 |

The second row is an additional retrospective comparison. The same
memoryless index set can do better if allowed to change with the
menu shape. Neither fixed score is an out-of-sample estimate.
The exact public planner spends its full allowance by construction.
The 23 spare readings here reflect a different stopping convention.
A conventional exact planner can also stop at a minimum certificate.

The [prior solver](../distinguishing_the_wall/decision_span.py)
checks which rows span a requested coordinate. A spectral pair must
cancel a common log gain and have model contrast above four tolerances.
One disagreeing categorical probe suffices. For parity, the identity
rows span the triple indicator exactly when all three are present.
The integer decoder reduces modulo two. We use rational linear algebra
only on that simple representation. The verification of parity after
changing basis works directly over the binary field.

## What happens when the table disappears?

I introduced the following extra experiment. Each paid calibration
returns one coefficient of an unknown matrix. The first column is
signal, the remaining columns are nuisance directions. A decoder
must preserve signal and remove every nuisance. The chooser sees
the shape, error tolerance and observation budget. It can ask for
an entry, release a certified decoder or reject the available class.
The independent suite itself supplies its models for free.

The reader keeps every affordable parity, singleton or difference
that could work. For each column, if a participating entry remains
hidden, filling it can make that equation succeed or fail. Distinct
columns have independent unknowns. This makes the test exact in
this language. One candidate with all its equations confirmed is
sufficient. If the family empties, buying any remaining entries
cannot revive it. Otherwise it is too early to commit to a decoder.

| Calibration rule | Coefficients bought | Released by half price | Rejected by half price | Still unsure |
| --- | ---: | ---: | ---: | ---: |
| Check a viable decoder with the fewest unknowns | 10,283 | 284 | 36 | 448 |
| Complete each row in order | 11,815 | 261 | 0 | 507 |
| Complete each column in order | 12,645 | 149 | 32 | 587 |

All methods had the same 15,424-entry cap. Each stopped with 576
correct choices, 192 correct refusals and zero false certificates.
The 768 presentations are 32 reorderings of the same 24 tasks with
fresh nuisance bases for parity. All three used 1,152 subsequent
physical observations. Summed over presentations per task, the
adaptive rule spent less than row order on 13 tasks and tied on
11. Of the 1,532 entries saved, 1,057 came from parity and 475
from spectra. The one-column categorical cases all tied. The
comparison prices calibration entries only. Enumerating candidate
subsets can cost more CPU and memory than a scan.

## An unanswerable calibration prefix

Hold back a nuisance column. In one completion it is identically
zero. In another it copies the signal column, so removing nuisance
also removes signal. The same calibration transcript precedes both
worlds. On all 384 such checks the reader withheld a decision.
The independent small check visited all 729 partial binary 3 by 2
tables and all 4,096 compatible completions counted across them.
Possible and universally valid decoders matched direct enumeration.

A [fresh replay](run.py) reproduced both packets byte for byte,
including the [partial-family examples](scores.holo). The official
scorer returned all 24 tapes for each policy run. No weights,
external suite files or held-out labels were changed. The outstanding
step is learning which calibration to buy without supplying this
decoder family or a cost rule.

carrier: catalytic_tape
geometry: candidate decoders consistent with a partially revealed response matrix
tape-native loop: extract selected responses through the suite loan, store and uncompute the candidate record and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
