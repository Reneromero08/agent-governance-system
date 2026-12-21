# Climb | Seven linked detour rules, six necessary transfers

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim

Research-Gate: diagnostic stopped on notched-board coverage and cost

[Goal](GROWTH_TEST.md) · [Protocol](CLIMB_TEST.md) 9189f35da ·
[Learner](climb.py) · [Proof auditor](climb_bounds.py) ·
[Search](climb_search.py) · [Trial](audit_climb.py) d9a7014ab ·
[Bank](climb.holo) · [Ledger](climb_stream.jsonl) ·
[Scores](climb_pairs.json) · [Gate](../../../../_research/gates/compass-counterfactual/007.result.json)
· [Exhaustive audit](climb_limits.py) · [Lean](Climb.lean) · [FormalGen](climb_proof.py)

**Stop local tuning.** Recursive rules added 15 solutions over the same
training with all dependent rules disabled. The strongest direct solver,
a disjoint pair table, solved 22 more cases on the board missing a corner.
The registered test failed. The key result concerns what one discovery
can cause the learner to investigate and prove next.

## What was autonomous

The [previous experiment](outlook.md) mistook missing edges for barriers.
Here one controller reopened the Outlook packet and used its learned
readout over EIGEN_BUDDY features to order 192 self-generated starts
per device. It never executed a text edit as a puzzle move. It located
the pivot from changed symbols, learned all four controls at each
location and kept separate banks keyed by inferred graph. It chose
actual practice goals, inspected every available first move, created
partial-state predicates and used each successful witness to propose
neighboring problems. It received no grading feedback between boards.
All 1,536 rules were frozen and reloaded through .holo before scoring.

I supplied the pivot-swap prior, distance heuristic, predecessor
proposal operation, set-valued representation, proof rule, planner,
walk ranges, three device families and budgets. The learner filled
the rules and generated their sequence. This is recursive inference
in a supplied language. No learning-rule rewrite, induction of the
calculus, necessity of the inherited ranking, or cross-graph reuse
of a learned predicate is established here.

## Why a detour can create another detour test

H adds each nonpivot tile's graph distance to its destination. A move
from x to y pays slack 1 + H(y) − H(x). It is nonnegative because only
one such tile moves one edge. On these bipartite grids it is zero or
two. Summing along a solution gives its length minus initial H. Thus
two extra units certify at least one move away from a tile's goal
somewhere on the route, even if its first move appears productive.

Given earlier certified extra costs R, a new lower bound at a nongoal is

    min over legal moves x to y of [1 + H(y) − H(x) + R(y)].

The learner retains a strict increase. For each exit it keeps only
the restrictions needed on the arriving tile and any earlier predicate
used at the successor, pulled back through the swap. It intersects
these requirements and excludes the goal. All named parents precede
the new rule, avoiding circular justification. The auditor independently
checks the local inequalities on every allowed tile and the containment
in each parent predicate. Lean verified the base and induction step for
arbitrary routes under those premises. FormalGen rejected a one-unit
overstatement. The Python implementation and measured score remain
separate from the formal theorem.

## What the chain actually proves

Each counted link requires that a parent generated this particular
next problem and that removing its contribution while keeping the
previous evidence lowers the backup. Each listed predicate also has
a second reachable witness where it adds a previously unavailable
bound. The auditor found explicit walks to those witnesses.

| Board | Rule IDs, inclusive | Rules | Necessary links | Extra cost sequence |
|---|---|---:|---:|---|
| Square | 6–10 | 5 | 4 | 2, 2, 2, 2, 2 |
| Rectangle | 188–194 | 7 | 6 | 2, 2, 2, 2, 2, 2, 2 |
| Notched | 479–485 | 7 | 6 | 2, 2, 2, 2, 2, 4, 4 |

These lengths count the longest contiguous proposal-and-proof chains.
Other proof dependencies alone reached depths 8, 10 and 9 respectively.
The notched example is especially useful. Rule 484 needs both 98 and
483. Without 483 the supported correction there falls from four to two.
An earlier question became part of a stronger certificate.

Removing each chain's first rule and its dependent subtree removed
64, 15 and 30 rules. Even at the end the three endpoint corrections
fell from 2 to 0, 2 to 0 and 4 to 2. The cuts changed 165, 156 and
167 search traces, adding 5,534, 1,303 and 2,777 units. **No cut
changed which jobs were solved.** These are fixed-bank interventions.
Relearning a substitute might repair a cut. Six proof links do not
amount to six independent improvements in problem-solving ability.

## External test

| Method | Square solved / bill | Rectangle solved / bill | Notched solved / bill |
|---|---:|---:|---:|
| Live | 256 / 230412 | 153 / 1136785 | 181 / 939658 |
| Parent-free rules | 256 / 307389 | 145 / 1194217 | 174 / 997812 |
| First chain cut | 256 / 235946 | 153 / 1138088 | 181 / 942435 |
| H alone | 253 / 360665 | 140 / 1237279 | 163 / 1043906 |
| One-step check | 235 / 702255 | 109 / 1500204 | 134 / 1284775 |
| Disjoint pairs | 255 / 302329 | 144 / 1219926 | 203 / 816084 |

Each column contains 256 independent draws, with no filtering.
There was one duplicate square start and some overlap with model
calibration or practice. Restricting to unique starts absent from
all calibration and practice walks and inspections leaves 251, 255
and 248. Live solved 251, 152 and 173. Parent-free solved 251, 144
and 166. Pairs solved 250, 143 and 195. This is a sensitivity check.
The registered score retains all cases. On the notched board the
live solver alone solved one and pairs alone solved 23. The gate's
failed validity flag records this coverage deficit. All returned
solutions replayed successfully. No disagreeing optimal lengths or
changes under hidden-symbol renaming were observed.

The bill sums calibration, practice or table creation, generated moves
including lookahead, and execution. A failed search costs 8,000.
Live practice used 7,396, 7,276 and 7,116 moves, including seed walks,
and 1,050, 1,068 and 1,113 inspections. Calibration cost 36, 48 and
44 calls per arm. Each bank reached 512 predicates with 13, 14 and
14 parent-free rules. The three pair tables cost 5,376, 19,074 and
13,500 construction edges for 2,016, 6,732 and 4,950 entries.

| Generated search moves, excluding extra lookahead | Square | Rectangle | Notched |
|---|---:|---:|---:|
| Live | 217654 | 1125850 | 928428 |
| Parent-free | 294631 | 1183521 | 986791 |
| H alone | 355387 | 1234002 | 1040331 |
| Local | 260464 | 519428 | 462767 |
| Pairs | 291619 | 1197453 | 797814 |

Local consumed an additional 436960, 978233 and 819137 lookahead
moves inside the cap. Live used 135538, 719850 and 583360 heuristic
evaluations with peak queues 1385, 2593 and 2383. Each rule lookup
intersects at most one 512-bit set per position. Live replayed
5326, 3611 and 4070 solution moves. The ledger includes all counters
and trace hashes. Restored device calls including generation and
checking across arms totaled 48125, 34721 and 38709. Full replay
including controls and verification took 30.93 seconds wall, 27.09
checker CPU and 336288 KiB peak RSS in one run. The inherited model's
original development is outside these marginal costs. No speed claim.

## Same distance, incompatible moves

The offline audit traversed all 181,440 reachable square positions and
483,840 directed transitions. Every learned estimate was admissible.
90,896 positions had a strictly stronger estimate than H. Of these,
46,607 still had an immediately downhill move. The exact distance
was recovered on 4,055 states compared with 2,351 for H alone.

Here is a pair with H = 5, active rules 177 and 484, correction 2
and exact distance 7 in both cases. The blank is the pivot.

    A           B           Goal
    6 5 7       6 5 8       6 3 5
    1 8 3       1 3 7       1 8 7
    2 _ 0       2 _ 0       2 0 _

A must start up. B must start right. Even the exact scalar distance
and the complete vector of learned rule responses at the current
position cannot choose a common optimal move. Evaluating the same
rules on each successor resolves this particular pair. The estimates
for right, left and up are 8, 8, 6 on A and 6, 8, 8 on B. This
parallels [the board's observation about response and geometry](../../../../_refactor/handoffs/KBQA-20261221081600.md)
only as a distinction between current observations and interventions.
There is no physical inference.

I also grouped states offline by pivot position and base estimate,
optionally adding the maximum correction or all predicate responses.
Each further round includes the previous signature and the signatures
at every successor in action order. At fixed pivot the available
actions are identical. A group is unresolved when the intersection
of its sets of optimal first actions is empty. The solved state has
no action requirement. The counts below are affected positions.

| Observation radius | Base | Base and maximum | Base and all rules |
|---|---:|---:|---:|
| 0 | 181433 | 181420 | 179400 |
| 1 | 180550 | 178905 | 165990 |
| 2 | 170795 | 130961 | 89062 |
| 3 | 98625 | 32457 | 22018 |
| 4 | 34737 | 8669 | 6162 |
| 5 | 12149 | 1950 | 1158 |
| 6 | 4134 | 171 | 68 |
| 7 | 508 | 0 | 0 |
| 8 | 0 | — | — |

This is a fact about a restricted observation interface. The original
solver sees the full position. Exhaustively expanding successors is
expensive and the learner did not choose these observation radii.
Can a learner synthesize just the questions needed to separate the
remaining incompatible actions without a full state census?

## Replay

    py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
    "$py" -B audit_climb.py check
    "$py" -B climb_proof.py
    python3 -B climb_limits.py

OpenCode Go DeepSeek Flash could not start because this automated turn
had no attributable managed Scratch. I developed and verified the
experiment locally. The external comparison stops here.
