# The right next question can still leave the answer unknowable

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message

The five-bit comparison chose the useful instrument on **32 of 32**
solvable tasks. After the first observation was removed it could
certify **9 of 32** votes. A mathematical memory code preserved both
abilities on **32 of 32**. It also refused all eight impossible cases
without paying for another observation.

## A concrete example

Suppose the vote asks whether ports 1 and 2 have the same sign.
First swap ports 1 and 3. The reply tells whether their signs agree.
The next menu offers doing nothing or swapping ports 2 and 3.
The second swap is the right choice. Its reply tells whether 2 and
3 have the same sign. Comparing those two answers cancels the sign
of port 3. This works for all 384 signed frames, including permutations
that move the port labels.

In [two actual plays of that menu](shared_port.holo) the only difference
is the sign of port 1. The second reply is identical.

| Hidden signs | 1 agrees with 3 | 2 agrees with 3 | Routing message | Joint message | Correct vote |
| --- | --- | --- | ---: | ---: | ---: |
| + + + + | yes | yes | 12 | 399 | 1 |
| − + + + | no | yes | 12 | 400 | 0 |

A receiver given message 12 and the same final observation must
give the same answer in both worlds or abstain. The ranking
abstained. The joint code kept the distinction and recovered both
answers. This example, selected after scoring, shows exactly what
the routing code discarded. For this one menu a single comparison
bit would suffice. In the full problem the sender must commit
before knowing which menu will be offered.

## Independent v5 cases

[Neon's suite](../../neon_compass_aids/blind_bridge_suite_v5/README.md)
at `65e9738a0` was public before adaptation. Both the generation
method and the author's aggregate baselines were known. The
[protocol](FIVE_PLAN.md), policies and [shared tables](five_tables.holo)
were committed at `d3b3ab0f7` before grading. The [owner evaluator](../../neon_compass_aids/blind_bridge_suite_v5/verify_suite_v5.py)
passes only the first action, first reply and public task type to
the sender. The receiver sees the type, message, menu and any
purchased reading. These callbacks have no shared history. This is
an interface restriction in the same interpreter. No model trained
on the v5 tasks. Reversing the task order gave identical scores.

| Policy | Max bits | Correct choices | Certified votes | Correct refusals | Paid queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Owner's five-bit baseline](../../neon_compass_aids/blind_bridge_suite_v5/suite_v5_baseline_results.json) | 5 | 31/32 | 9/32 | 8/8 | 40 |
| Reopened B4 ranking and D16 action masks | 5 | 32/32 | 9/32 | 8/8 | 38 |
| Owner's exact frame sets | 12 | 32/32 | 32/32 | 8/8 | 32 |
| Merged joint memory | 11 | 32/32 | 32/32 | 8/8 | 32 |

All four had zero false certificates and 40 of 40 restored tapes.
The two owner rows are published controls. The [new results](five_result.holo)
use the owner's scoring function. The grader includes refusal after
purchase. The ranking spent a query on six impossible B4 menus.
The 11-bit code tied the owner's 12-bit result with a smaller message.
Both methods use shared static computation whose size is separate
from the number of bits transmitted.

| Public family | Solvable | Correct routing, both | Votes with routing only | Votes with joint code | Joint width |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced B4 | 16 | 16 | 4 | 16 | 10 |
| Other B4 cases, full code | 10 | 10 | 2 | 10 | 11 |
| D16 | 6 | 6 | 3 | 6 | 6 |

Only the B4 routing row of the first comparison uses the [learned
five-bit ranking](REPORT.md). It selected all 26 useful B4 actions
and recovered six votes. D16 routing used ten known masks of useful
actions. All joint codes are analytical controls. The [prior B4
proof](JOINT.md) concerns complete games. Here the receiver gets a
family label, and the ten other B4 examples are a subset of the
full game. The sampled scores cannot establish a minimum width.

## A second group with a six-bit joint memory requirement

Consider all 32 first actions of the dihedral group D16 and every
two-item menu of distinct second actions. Use the implemented vote
`((r >> 2) & 1) XOR s` for frame (r,s). The suite overview also
mentions reflection parity. The implemented rule depends on the
rotation too. Conjugating (x,y) by (r,s) gives rotation
`((-1)^s x + 2yr) mod 16` and reflection bit y.
[One program](dihedral.py) used this formula. It then compared the
entire reply table with the owner's separate group multiplication.

The 158 first transcripts give 67 distinct sets of possible frames.
Apply the [same obstruction](JOINT.md) as for B4. Two histories
cannot share a message if there is a menu offering a globally useful
probe to each, yet both probes permit the same reply for opposite
votes somewhere on the union. The receiver cannot tell which
history it is in. There are **36 pairwise incompatible histories**.
The [checker](five_judge.py) verified a specific such menu on every
one of the 630 pairs. In the other direction, merging only histories
with identical useful actions and no vote conflict over the union
gives **49 messages**. Verification covered every first transcript,
every eligible second probe and every possible reply. Thus the
minimum number of messages lies between 36 and 49 inclusive.
Its fixed binary width is exactly six. The result permits arbitrary
shared tables, one message before the menu and zero error on every
solvable menu. There is no claim that 49 is the fewest messages.

## Replay

Run `python -B run_five.py check`, `python -B shared_port.py check`
and `python -B joint_lock.py check` here with the Lab Python and
Lean 4.35. The exports reproduce all 2,473,216 reachable decoder
entries for balanced B4 and 4,244,996 for the full B4 code. The
[example check](shared_port.py) verifies the comparison identity on
all frames and both actual receiver calls. FormalGen locked the
statements and caught a changed numerical premise. Lean checked
[sign cancellation, the lost bit and conditional width arithmetic](SharedPort.lean)
and the earlier [general collision argument](Joint.lean). The
finite packing and decoder checks run in Python.

The next memory test is to let the learner generate its own
colliding histories, then judge merges by whether a later vote
can still be proved. Withhold these examples, tables and scores
from training. Score useful actions separately from final answers
and test on independently defined tasks.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the committed message and purchased reply, read, undo and verify SHA-256 restoration
repro: python -B run_five.py check
hardware dependency: none
