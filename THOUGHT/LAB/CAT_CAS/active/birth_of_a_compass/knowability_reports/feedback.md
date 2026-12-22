# A wrong ordering taught the Compass a new byte measurement

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generating a measurement from whole-decision failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim

Research-Gate: diagnostic exact feature discovery with stopped transfer for compass-counterfactual/036

**STOP_LOCAL_TUNING.** The learner found an exact internal measurement
from decision feedback. It used that measurement in eight of twelve
new programs. The overlap family missed both registered margins.
[Protocol](FEEDBACK_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/036.plan.json)
· [Registry](../../../../_research/gates/compass-counterfactual/036.result.json)
· [Paired results](feedback_pairs.json).

## What changed after a mistake

The observer predicted whether a four-byte input would be accepted.
Each reply told it only whether its prediction was correct. In a
binary task this reveals the decision. It did not reveal the pairing,
which part was wrong, a numerical intermediate or any scored examples
of the operator to learn. The service privately compared the exposure
of one pair with another. The observer could choose the inputs.

Round 15 held the first two bytes at (150,210) and changed the others.
The leading expression on ports 2 and 3 was absolute difference.

| Changed pair | Old measurement | Predicted bit | Observed bit | Later inferred measurement |
|---|---:|---:|---:|---:|
| (60,0) | 60 | 1 | 0 | 60 |
| (150,165) | 15 | 0 | 1 | 195 |

The positive case scored below the negative one in an identical context.
No increasing threshold on the old measurement can reconcile those
two observations. The observer eliminated it. Its earlier leading
hypothesis on ports 0 and 1 had already fallen in round 7.
The replacement in the [frozen selection](feedback_selection.json)
was `1a1b---1a-b--` in postfix notation. Here 1 loads 255 and
D(x,y) takes the positive part of x minus y. The six operations compute

    H(a,b) = D(D(255,D(a,D(255,b))),D(D(255,a),b))
           = 255 - |a+b-255|.

The two inner penalties are the excess and shortfall of the sum relative
to 255. Only one can be positive. This is exactly the evaluator's
unrevealed exposure score on **65,536 of 65,536** byte pairs, checked
after freezing. Ordinary absolute difference agrees at every black-white
corner, so those alone cannot identify the measurement.

In the gap family the learner used H a second way. With scores u and v,
it computed H(D(u,v),D(v,u)). The arguments sum to |u-v|, at most 255,
so H returns the gap exactly. The [expressions](feedback_programs.json)
show this composition in all four gap programs. The learner was never
given this identity.

## Evidence and attribution

The initial 16 decisions exhibit both answers on both slices of every
input, excluding arbitrary-length single-register programs by the
[035 argument](bytecode.md). The implementation then allowed branching
and enumerated 8,092 distinct behaviors on an 18 by 18 grid. There
were 78 expression and port assignments after the corners. On each
round the active arm scored 64 proposed row pairs per pair of ports
before filtering, seeking opposing orders among current survivors.
The [observer](feedback_observer.py) used no prior 035 learned library.
It compared rows across the entire history with the other ports fixed.

| Source arm | Paired inquiries | Pairs with different replies | Survivors | Fresh ordering violations | Installed |
|---|---:|---:|---:|---:|---|
| Active | 40 | 10 | 2 | 0/25 | H |
| Passive | 40 | 15 | 46 | 8/25 | none |
| Corners only | 0 | 0 | 78 | 8/25 | none |
| Cyclically shifted replies | 40 | 20 | 0 | no candidate | none |

Survivors count the enumerated grid representatives and their bindings.
The [independent check](feedback_verification.json) was allowed only
to veto one frozen choice. It used 80 fresh matched pairs off the grid,
25 of which had opposite outcomes for the live candidate. No choice
was revised after that test. Reversing target calibration order and
complementing then decoding feedback changed no live program or score.

The passive arm encountered more changing answers yet eliminated fewer
hypotheses. Active queried only the two port pairs with survivors after
the corners. Passive queried all six. This comparison tests that whole
choice policy. It cannot isolate the benefit of ranking disagreements
from the benefit of skipping irrelevant pairs.

Two candidates survived from round 31 on. The source compares H on
ports 2,3 against H on ports 0,1. Reversing the roles and complementing
both scores preserves every decision. A byte score on the other pair
can therefore also explain the order. The size and lexical prior broke
the tie. Exact recovery in this run does not imply that preference bits
uniquely determine the hidden numerical scale.

## Transfer and the stop

The library was sealed before target calibration. Each target then
provided only whole-program examples. All twelve required complete
agreement on binary corners, the five-level grid, new uniform bytes and
three archived image streams, 11,114,384 tuples per family. These
correlated windows are not independent trials.

| Family | Live | Cold deletion | 035 library | Interpolation | Passive | Corners | Shifted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Directed gain | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| Overlap | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Absolute gap | 4 | 0 | 0 | 0 | 0 | 0 | 0 |

The gate required three solves, a one-task lead and a two-task deletion
effect in **every** family. No overlap program reached a fit. Yet
overlap equals D(u,D(255,v)), a 14-subtraction expression including the
two H calls. This algebraic witness was identified after scoring and
never entered the search. The language is sufficient. The fixed beam
stalled before exhausting its budget. The ledger does not establish
which intermediate the beam lost. No tuning, replacement or retry.

This is one designed source with an informative ordering. The experiment
designer supplied clipped subtraction, permission to branch, the
monotone-context hypothesis, search, verifier and target problems.
The learner chose the probes, eliminated hypotheses, selected an
executable feature and composed it. It did not invent its own verifier
or search procedure. No NativeEigenCore training or direct intermediate
supervision occurred. See the [service](feedback_service.py) and
[acquisition and scoring](audit_feedback.py).

## Costs and verification

The active source used 16 corner, 80 adaptive and 160 verification
decisions. Accounted per using family, 31,063 catalog vector
subtractions plus six verification steps cost 10,065,372 scalar
subtractions. Logged acquisition order comparisons were 204,289 live
and 381,179 passive, excluding verification and host ranking.
The following totals include setup. All arms fit on the same 584
target rows per family.

| Family | Live fit vectors | Cold | Prior | Live target scalar subtractions |
|---|---:|---:|---:|---:|
| Gain | 38,067 | 69,797 | 1,061,005 | 1,047,960 |
| Overlap | 389,681 | 57,122 | 1,006,441 | 52,856,200 |
| Gap | 110,836 | 52,489 | 813,026 | 11,844,792 |

See the [full ledger](feedback_ledger.json) for other arms and errors.
Discovery, fitting and grading respectively cost 0.40, 4.31 and 3.23
process CPU seconds, peak RSS 420,704 KiB. Independent verification took
4.19 CPU seconds. Replay reproduced all five JSON files byte for byte.
Plan `39ef502ee` preceded implementation `981427288`. A missing SHA-256
import in the verifier was corrected after recording. The acquisition,
scoring, seeds and thresholds stayed frozen. The verifier shares the
catalog generator and input recipes, separately interprets every
catalog entry, checks eliminations and recalculates transfer answers.
The exact query selection policy is checked by replay.

Run beside this report with repository Python.

```bash
py=../../../../../../.venv-linux/bin/python
"$py" -B -W error verify_feedback.py
"$py" -B -W error audit_feedback.py check
```
