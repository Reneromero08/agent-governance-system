# Two linked discoveries, with a limit that training cannot cross

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reflex.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive falsification and reuse with online Eigen updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic recursive links, separate transfer result and competitive loss on compass-counterfactual/028

[Persistent moonshot and protocol](REFLEX_TEST.md) · [Capability rules](reflex_capability.plan.json)
· [Price plan](../../../../_research/gates/compass-counterfactual/028.plan.json)
· [Capability evidence](reflex_capability.result.json) ·
[Registry](../../../../_research/gates/compass-counterfactual/028.result.json)

**The longest verified chain was two.** Three of 36 devices reached
that depth. Warm transfer passed. Recurrence missed the preregistered
coverage floor. Online learning and competitive advantage failed.
No strict link required its parent's weight update under the separate
update knockout. No open-ended intelligence or autonomous language
invention claim follows from the result.

## The integrated run

A new machine has two anonymous reversible actions and one binary
measurement. The [022 operation](protocol_language.md) supplies the
permutation whose local cycle parity the lamp reads. The reason for
that choice was the [027 power alias](strategy_stop.md). The service
can reset an anonymous worker and apply words before reading the lamp.
This access is a new experimental assumption.

The Compass groups workers that every measurement so far treats alike.
It challenges that provisional equivalence by composing available words.
A word that actually breaks a tie becomes an operand for future experiments.
The choice and number of promoted words come from the run. We supplied
the grammar, the odd-cycle sensor, exact grouping, the reward, update
law and limited budget. Human intervention between promotions was zero.

The [learner](reflex.py) updates a private instance of EIGEN_BUDDY's
[NativeEigenCore](../../../../EIGEN_HOLO/eigen_buddy/core/engine.py)
and a real scoring head after each challenge. The fraction of previously
tied pairs separated is its teaching signal. Both successful and failed
measurements enter the history. The next choice uses the restored weights
and history after a typed .holo round trip. No shared checkpoint was modified.
The frozen first [027 policy](protocol_strategy.holo) chooses measurements
for identifying each hidden worker from the acquired columns.

FormalGen locked [two conditional Lean statements](Reflex.lean). The
kernel verified both without axioms and a changed statement was rejected.
One proves strict refinement while preserving earlier distinctions.
The other proves that a relation respecting the lamp and closed under
the actions respects every continuation. The proof gates the run.
The [independent checker](verify_reflex.py) tests the physical hypotheses
using a second cycle implementation and iterative partition refinement.
Lean did not verify the neural model or the Python execution.

## Which discoveries enabled another?

The live learner promoted 144 measurements in 226 post-seed experiments
on fresh machines. Its first newly separated pair was recorded before
analysis. For 59 promotions no shorter word can separate that pair.
That is stronger than counting changes to a representation.

We replayed 131 parent positions twice each. In one replay the parent
remained a reading but lost its operand status. Repurchase and new
compositions were allowed. The second replay withheld only that step's
weight update. Replanning continued to the original deadline. Among 96
direct parent-child relations, removing operand reuse lost the child's
distinction 21 times. Skipping the update lost it six times. Four
operand links survived the minimum-length requirement at both ends.
None of those four were lost on removing the update alone.

| Machine index, zero based | Required operand | Child | Pair split by child |
|---|---|---|---|
| Ring 6 | XYY | XYYY | 0, 7 |
| Ring 6 | XX | XXX | 0, 31 |
| Grid 7 | XX | XXX | 2, 3 |
| Grid 11 | XX | XXX | 5, 6 |

For example, on Ring 6, XYY made XYYY available. Replanning without
the operand bought XYY again, then tried XXYY, XX, YXX and XXX.
Workers 0 and 7 remained tied. This is causal dependence for this
policy under a deadline. It does not rule out a different planner.
Two devices per family were required. The counts were 1, 2 and 0.

## Weight learning and price

| Correct worker identities | Ring / 420 | Grid / 588 | Layer / 660 |
|---|---:|---:|---:|
| Live | 175 | 189 | 243 |
| Cold start | 161 | 175 | 232 |
| Warm weights frozen | 174 | 189 | 255 |
| Warm core frozen, train head | 174 | 189 | 255 |
| Reward delayed one step | 183 | 185 | 255 |
| Best registered rival | 191 | 198 | 267 |

Nine native-core tensors changed during 55 warm updates. The warm
learner beat cold by 14, 14 and 11 diagnoses. Transfer passed the
six-per-family floor. Ongoing updates changed experiment sequences on
20 of 36 devices relative to freezing the warm learner. The frozen
learner solved 618 versus 607 live. Weight movement alone is a poor
proxy for progress. No evidence that the native core is uniquely required.
Negative traces matched exactly. Price **STOP_LOCAL_TUNING**.

## Two different limits

On 15 machines (5 Ring, 4 Grid, 6 Layer) the initial lamp was constant.
All actions are permutations. A constant measurement composed with
any permutation stays constant forever. Those machines account for
16,589 of 18,696 unresolved pairs. The other 2,107 unresolved pairs
are separable by some word. Four machines had no remaining ties.
This distinction follows from the physical closure check after the run.
A better search over words alone cannot address most of the residual.
Changing what the learner can measure would be a different mechanism.

## Receipts

Plan dedc9c8f2, preflight passed, code 78ced2400. One census, byte-identical
replay and independent verification. [Runner](audit_reflex.py) ·
[Service](reflex_service.py) · [Training](reflex_training.json) ·
[Warm weights](reflex_warm.holo) · [Paired prices](reflex_pairs.json) ·
[Ring](reflex_ring5.jsonl) · [Grid](reflex_grid7.jsonl) ·
[Layer](reflex_layer5.jsonl). Each stream includes both counterfactual
replans. The first terminal packet per family is also saved beside it.
Every transient packet is reproducible by digest.

The warm bill of 79 columns and 2,370 scalar readings is charged
per family. Live totals were 190, 194 and 187 columns, 8,954, 12,010
and 12,724 scalar readings, and 47,596, 65,536 and 65,030 permutation
steps. The causal audit separately used 51,197 scalar readings.
The record process used 18.11 CPU seconds and peak RSS 420,704 KiB.
Independent verification used 0.64 CPU seconds. No restoration failure.

    py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
    "$py" -B -W error audit_reflex.py check
    "$py" -B -W error verify_reflex.py
