# When a negative reading changes meaning

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query

On four switches the old reader asked about 0, 1 and 2 individually.
Three negatives led it to name switch 3. The [new conflict
record](discover20.holo) retains thirteen explanations for that
transcript, representing twelve distinct supports. A device that
only fires when a probe contains *all* active switches would give
three negatives for any pair. Switch 3 need not even be active.

## How the repair was made

[Reader 20](reader20.holo) starts at [19](MEMORY.md), which learned
when two histories may share an answer. It used that comparison on
the inherited reader's conflicting claims, then as a selection test
on the candidate experiments. During calibration only, two unnamed
devices gave 420 paid answers in total. For each device, try all
fourteen nontrivial questions on all fifteen nonempty supports of
four names. The learner reused the relation classes of reader 14.
Disjoint and complete probes were predictable. Partial intersection
gave both replies. A single prediction table was impossible. Fitting
by device and forgetting the names left tables 4 and 6, containment
and overlap. This is identification within an inherited language.

The block grammar, the device shift, the choice to model stable
devices separately, and the goal of finding two witnesses with a
final test were supplied. The learner searched for the probes,
decisions, partition and interpretation within that grammar.
No single probe passed. Two plans survived out of 64 conditional
pairs, each the reverse order of the other. Two of five split
procedures met the budget. The inherited writer installed ten bytes
of instructions recovered from EIGEN_BUDDY weights in a new process.

## What it asks

Take a block containing all activity and split it as evenly as
possible. Ask about each half. No law label is available.

| Left | Right | Consequence |
| ---: | ---: | --- |
| 1 | 0 | All activity lies on the left. Keep both devices possible. |
| 0 | 1 | Continue on the right with either device possible. |
| 1 | 1 | Both halves contain activity. The device detects overlap. |
| 0 | 0 | Both halves contain activity. The device requires containment. |

If only one name remains it is the answer, even if the device type
is still unknown. When both halves contain activity, find one
witness in each. On the overlap device, ask for the right child.
On the containment device, ask for the right child **and everything
outside the current block**. Either way a positive sends the search
right. The last question checks for activity beyond the two witnesses.
If there is more, the current program withholds an answer.

For example, with active names 0 and 2 among four, two negative
half readings now mean that both halves contain activity. The very
fact that neither half suffices tells the controller which
experiment to perform.

## Cost and a tight case

Write h for the ceiling of log base two of n. Each shared descent
costs two bits. A split at level d, counted from one, leaves two
witness paths of at most h minus d bits each, plus one challenge.
So the cost is at most 2h + 1. All singletons and pairs are
recoverable under either fixed noiseless law. Larger sets must
never be certified incorrectly.

For n a power of two at least four, this worst-case bound is
tight for a deterministic binary protocol with these requirements.
Every different singleton or pair needs a different answer. For
a fixed pair, its two devices need separate transcripts too.
Otherwise every question on their common path treats the two
members identically, making a singleton follow that path as well.
So the required small cases occupy at least n + 2 times the number
of unordered pairs, exactly n squared leaves. A triple needs at
least one other leaf, even if it is a refusal. Depth 2h is too
small. This counting argument is on paper. [Lean](ChangedSensor.lean)
verifies the split, witness, last-test and common-path facts.
It does not verify the entire program or the counting argument.

## Audit

Five and six names gave 188 development trials. The old reader had
74 exact and 83 wrong, spending 914 readings. The new reader had
72 exact, none wrong and 116 unresolved, spending 1,120 readings.
Those 72 cover every singleton and pair. Development does not
measure generalization.

The historical verifier requires the earlier FormalGen auditor.
An initial direct retention run with the current auditor rejected
the changed identity. A second check caught the difference between
integer question IDs sorted before serialization and JSON string
keys sorted after reopening. [Cold verification](sensor_cold.py)
requires exactly the fourteen expected keys per device and support,
reconstructs their original types, checks a lossless round trip
and verifies the original writer hash. The first weights and event
stay unchanged. The historical process and live proof are separate.

The live process first produced its receipt then exited with signal
15. The separate repeat exited cleanly and matched that receipt.
[Rollback and retention](retention20.holo) preserved all earlier
instructions, 1,325 original responses and 1,216 earlier writable
responses to maximum absolute error below 1.34e-15. [Four proof
obligations](sensor_law.holo) passed with empty axiom lists.

## Transfer

[Plan](SENSOR_PLAN.md) at f04e1bd15. Code, model, controls and
grader sealed at 81458d6f8. [Scored records](sensor_transfer.holo)
include the transcripts and exact remaining families on the raw
panels. Run `python -B run_sensors.py check` with the Lab environment
and the archived verifier dependency described in [MEMORY](MEMORY.md).
The original owner's saved JSON lists script digest cb8fe4a7,
different from eae7c323 at ac206fd1d. We regenerated the cases
from the committed Python source and rescored every arm. This
reproduced the two relevant baseline counts independently.

| Raw columns | Cases | Reader 16 right / wrong | Old questions, exact decoder right | Reader 20 right / wrong / open | Hand right |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent inputs, public | 20 | 5 / 15 | 4 | 10 / 0 / 10 | 10 |
| Shared inputs, public | 42 | 13 / 0 | 11 | 12 / 0 / 30 | 12 |
| Independent, fresh seeds | 30 | 6 / 24 | 0 | 18 / 0 / 12 | 18 |
| Shared, fresh seeds | 30 | 18 / 0 | 12 | 18 / 0 / 12 | 18 |

The last sixty cases use the independent generator with our own
seeds, irregular sizes and the last name always active. On the
original shared set a previously solved triple is lost. The exact
decoder on old questions and the hand construction made no wrong
claims. Reader 20 used 1,623 readings versus 1,441 for the parent
and 1,631 for the hand rule, at the same cap per bank. Column cells
accessed were 25,175,257, 10,448,243 and 25,438,392 respectively.
The tape was disturbed and restored on all 366 executions. The
guard and exact decoder are post-processing of the same old run.

The separate [verifier](sensor_control.py) reduces containment to
overlap by complementing the probe and negating the response.
It carries all nonempty subsets of the allowable names that meet
all positive clauses. Direct enumeration verified its families
through eight names in the transfer sweeps.

- All 16,116 nonempty cases on 7 through 12 names gave 616 exact,
  15,500 unresolved and zero false. The older controller had 8,001
  wrong. An exact decoder on those older questions recovered 692
  correctly, including 371 larger supports but only 251 of 502 pair
  cases. The new program solves all 502. Its own transcripts would
  allow 90 further answers without another purchase.
- All 22,000 singleton and pair cases at 16, 32, 64 and 128 names
  were exact under both the learned and hand rules, at 315,224
  paid bits each. Across 360 sampled cases at 257, 1,024 and 8,192
  names both recovered 144 and withheld 216 with zero errors.
- Flipping the first bit on eight names broke the model. The new
  reader and hand rule each issued 92 wrong answers on 510 trials.
  The parent issued 357 and the exact noiseless guard on the parent
  still issued 104. None of these policies corrects corruption.

The next problem is to infer when the remaining family is already
unique, retaining the unchanged questions and held-out failures.
The stronger problem is to preserve safety under a wrong reading.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_sensors.py check
hardware dependency: none
