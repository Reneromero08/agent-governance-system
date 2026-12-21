# Can one proven detour generate its successor?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/007

[Goal](GROWTH_TEST.md) · [Before](outlook.md) · [Gate](../../../../_research/gates/compass-counterfactual/007.plan.json)

Outlook found 22 apparent barriers and no necessary ones. Change the
mechanism. A complete cut across the possible first moves can certify
a loss. Pull evidence through this cut, compile reusable predicates
and let the learner generate new practice cases from the result.
No tuning on this trial.

## Interface and supplied structure

One controller carries the frozen outlook.holo value estimate as a
priority for self-generated seeds. The old edit programs have no
meaning after a change of controls. Retain the packet but never execute
an old edit as a direction. Retain learned laws scoped by the inferred
graph. No task feedback or changes to the learner between discoveries.
All arms have access to the same inherited packet.

Each device shows a permutation of distinct symbols and offers four
anonymous actions. By contract, the same pivot swaps with one neighbor
or stays put. Neighbors depend only on the pivot location. Adjacency
is undirected. Learn the pivot by intersecting changed symbols and
map each location's four actions from one reached witness. Refuse
ambiguity. Confirm reversibility. The controller gets no board shape,
action legend, graph, solutions, practice examples or future jobs.
The permitted prior includes the swap law, additive single-tile graph
distance H to the target excluding the pivot, the backup operation,
subset constraints, a practice queue and a shortest-path planner.

## Discovery

A move x to y incurs slack 1 + H(y) - H(x). Start with residual bound
R zero. For a nongoal, pay for every possible changing move and take
the minimum slack plus known successor residual. A strict increase
certifies an obstruction under the current model. Generalize the
demonstration to a conjunction of per-position sets of acceptable
destination labels. Pull child conditions back through each swap
and exclude the true goal. Keep only needed child premises when
the local slack suffices by itself. Verify all preimages independently
and recheck the exact minimum on the witness. Any invalidity fails.

Generate 192 starts internally by taking walks of length 6 to 36
from the identity, avoiding immediate reversal if possible, seed
Random(937100+n) per graph of size n. Prioritize by the inherited
estimate. Seek a trap by following minimum estimated cost along a
simple descending path. Whenever the learner adds a verified rule,
offer all of that witness's neighbors as new problems. Give these
generated problems priority over new starts. Skip an unchanged
inspection at the same rule count. Stop at queue exhaustion, 2048
inspections or 512 rules. No externally provided number of stages.
Charge all attempted moves. Restrict active deployment to the matching
graph. Freeze the bank before scoring.

Count rule depth separately from causality. Require that the prior
witness actually proposed the next problem, that removing its rule
alone at fixed earlier knowledge strictly lowers the next backup,
and that new claims hold beyond the original state. Compute the
longest contiguous chain with those properties. Also test the most
dependent endpoint by removing its first rule and every rule that
requires it. Report alternate proofs and whether optimal search
changes. A local proof dependency cannot establish that an alternate
training run would fail. Keep that limitation explicit.

## Fixed workloads and controls

One trial using a 3 by 3 grid, a 3 by 4 grid, and a 3 by 4 grid with
its upper left corner missing. Use four compass moves. Random(937201+i)
with zero-based index to shuffle locations and actions, then draw
256 walks of length 20 through 70 per graph from a common target.
Pivot initially at the bottom right. Suppress immediate reversal where
possible. No filtering or replacement. Normalize symbols to goal slots.
Use the same search on a hidden bijective symbol renaming as a sham.

Use A star with reopening, smaller remaining heuristic then insertion
order on ties. At most 8000 nontrivial generated transitions per case.
Charge any cap failure 8000. Charge calibration calls, practice
transitions or table construction plus search transitions and primitive
solution replay. Report runtime, memory, validation, and heuristic work
separately. Direct comparators use H, H plus a one-move minimum without
stored rules, and additive disjoint pairs of nonpivot tiles in goal
order with a final singleton if needed. Build reverse 0/1 tables
charging one for moving a member, zero otherwise. Charge the table
edges and explicit one-step lookahead as generated moves. Also report
search-only costs so the comparison does not hinge on that convention.

Compare against disabling the use of learned children while retaining
every parent-free predicate and all training costs. Full controls
and paired tasks planned before outcomes. Check solved paths against
the actual device, lengths against independent shortest paths or
admissible certificates. Complete the ledger once even on a loss.
Close the gate on any failed margin. No local tuning.
