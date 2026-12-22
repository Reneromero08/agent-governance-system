# The Compass learned to answer long experiments it never performed

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic signed composition passes with failed depth and price tests for compass-counterfactual/032

[Plan](COFRAME_TEST.md) · [Capability](coframe_capability.result.json) · [Competition](../../../../_research/gates/compass-counterfactual/032.result.json) · [Moonshot](REFLEX_TEST.md)

## Decision

STOP_LOCAL_TUNING. Two of seven capability criteria passed. The learner
composed short observations into correct long predictions in every family.
The signs mattered. Transfer, learning, both chain tests and single-update
mediation missed their thresholds. The simpler analytic choice alone
produced 415 exact answers against live's 409. No competitive win.

| Family | Live exact / 512 | Abstained | Correct without edge signs | Direct | Shortest | Newest | Uniform | Source restart | Warm restart | Frozen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tree11 | 122 | 390 | 66 | 123 | 103 | 60 | 68 | 122 | 121 | 121 |
| mesh12 | 105 | 407 | 60 | 110 | 92 | 52 | 63 | 114 | 114 | 114 |
| full13 | 182 | 330 | 97 | 182 | 184 | 102 | 166 | 182 | 182 | 182 |

Each success required the entire response column, respectively 2,048,
4,096 or 8,192 worker bits. All 409 live predictions were exact. The
remaining 1,127 were abstentions. Exact coverage was 26.6%. Literal replay
covered zero by design. Removing the edge signs on the same observations
changed 186 correct answers to errors. This is a separate test from the
complemented-symbol replay, which matched fully. No pooled promotion.

## What the learner discovered

The earlier [depth ceiling](pullback.md) motivated a family with a
guaranteed opening. Three reversible involutions reach at most ten axes
within two letters. The graph is connected and all axes have independent
bits. Every device therefore contains a pair needing three or more steps.
We chose this signed hypercube as a test environment. Its success cannot
establish that all knowability has this geometry.

The policy saw ordered binary readings on anonymous workers. Equal
columns up to inversion became a single state with an orientation.
Previous experiments became edges between states. With the signed table
it propagated possible future questions until each ran into an unknown
step. Those gaps generated the next candidates. NativeEigenCore learned
from the reduction of unresolved probability. The algorithm for making
this table, the scoring rule and the physical access were supplied.
The learner chose the sequence and inferred the actual states and signs
without an answer key or human stages.

[FormalGen and Lean](Coframe.lean) verified the laws for moving a signed
equivalence through an action, composing it and reversing it. The .holo
restore rebuilt the table before use. The longest live calibration word
had six letters, the shortest test had 23. For example, on tree11 device
zero the restored model correctly predicted every bit for
`CABACABCBABABABCBABCACACBC`. The hidden endpoint was axis 3, inverted.

## How far the chain went

All 24 machines reached a first witness needing at least three letters.
The learner uncovered 96 axes at minimum distance three or more, and
all axes on 14 machines. A long route is different from a sequence of
discoveries that each remain necessary after replanning.

| Family | Strict depth two | Strict depth three | Whole-axis depth three | Removed operands repurchased |
|---|---:|---:|---:|---:|
| tree11 | 2 | 0 | 0 | 37/37 |
| mesh12 | 2 | 0 | 0 | 48/48 |
| full13 | 0 | 0 | 0 | 52/52 |

Of 189 parent-child links, five lost the first witness by the deadline.
Four passed both minimum-distance checks. The same four passed the
single-axis witness rule. Each stood alone. Skipping just a parent
gradient changed four of 137 continuations and lost no child witness.

The [recovery audit](coframe_obstruction.py) explains the large difference
between discovery and dependence. All 137 removed programs were bought
again, 132 on the next step. Only one of 189 child axes was present by
the original discovery step in the cut. By the common deadline, 184
were present. These descriptive counts do not change the depth verdict.
The cut kept observations and learned transitions, and the menu explicitly
allowed reacquisition. A late successful repair is evidence against
necessity at that deadline.

## Post-hoc obstruction to answering more questions

The [parity proof](CoframeParity.lean) and [independent alternate-sign
check](coframe_obstruction.py) use the hidden wiring only after scoring.
If an unseen unoriented edge occurs an odd number of times in the test,
reverse its sign at both ends. This remains an involution. Every acquired
answer stays the same while the test column is complemented. Neither
model can be selected from those calibration answers alone within the
class of signed involutions. No claim about a restricted seed list.

On tree11 device zero, `BACABACBCABABACBCACABABCBACBABCB` crossed
the unseen A self-loop on axis 7 once. Flipping that one sign reverses
all 2,048 answers without changing any observation the Compass bought.

| Family | Abstentions | Verified opposite answers | Unresolved by this argument |
|---|---:|---:|---:|
| tree11 | 390 | 368 | 22 |
| mesh12 | 407 | 369 | 38 |
| full13 | 330 | 227 | 103 |

That certifies ambiguity for 964 of 1,127 abstentions. Even an ideal
decoder on these observations could guarantee at most 572 of the
1,536 tests over that model class. The remaining 163 omissions may
still depend on unknown wiring. No score is awarded for them.

The next distinct mechanism would make the observer construct two
consistent models and generate a separating experiment from their
disagreement. The parity certificate presently belongs to the auditor.
A new test must withhold true routes, require the learner to produce
its own witness, and control for direct unresolved-mass selection.

## Costs and replay

| Family | Live columns / updates | Live scalar reads / actions | Best reads / actions |
|---|---|---|---|
| tree11 | 196 / 184 | 308,224 / 1,488,384 | 294,912 / 1,433,600 |
| mesh12 | 204 / 192 | 635,904 / 3,192,320 | 635,904 / 3,192,320 |
| full13 | 220 / 208 | 1,389,568 / 7,050,752 | 1,376,256 / 6,881,280 |

Each using arm pays for the source again in each family. Actual live
source used 52 columns, 48 updates, 205 candidate evaluations, 13,312
reads and 54,784 actions. The fresh stream took 440 further updates and
2,672 candidate evaluations. Every measured worker action and reversal
is counted at scalar equivalent, with packed-column simulation. No
direct test query enters prediction. Hidden truth evaluation, tape
round trips and replay costs are included in the process measurements.
The 274 offline forks used 3,594 extra columns and updates, 19,161,088
reads and 113,864,704 actions. Whole census including controls took
33.32 CPU seconds with peak RSS 420,704 KiB. Byte replay took 34.62 CPU
seconds and independent verification took 1.38 CPU seconds. No tape
or budget failure. The post-hoc parity audit is separate.

From this directory restore the four packets, then run the sealed
comparison, independent verifier and ambiguity audit. The prose checker
read the adjacent numeric gain and hexadecimal mask as a multiplier.
Diagnostic JSON wrappers preserve all four packets. The first
command checks their original byte hashes, writing only if absent.

```sh
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
python3 -B coframe_packet.py
"$py" -B -W error audit_coframe.py check
"$py" -B -W error verify_coframe.py
"$py" -B -W error coframe_obstruction.py
```
