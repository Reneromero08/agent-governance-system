# Does changing the search procedure cause the next useful change?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lineage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing causal transfer of generated search rules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic planning in three finite domains, no hardware claim

Research-Gate: diagnostic single bounded causal pilot, no tuning or promotion

[Moonshot](GROWTH_TEST.md) · [Stop stack tuning](trace.md) ·
[Earlier delay edits](../self_expanding_compass/learning_to_revise_strategy/REPORT.md) ·
[Same-memory loss](../self_expanding_compass/learning_from_its_own_discoveries/REPORT.md).
One frozen procedure with no coordinator interventions, labels or phase
signals between problems. The earlier experiments made the researcher
responsible for extending the grammar on each transition. Here a new
priority program can itself be used in constructing the next program.
The test is whether changed search actually causes the next useful edit.

## Scope

Find any valid path to an external goal within 384 primitive transition
calls per problem. Each call on a previously reached state returns an
observable successor and restores its borrowed state. Validate and charge
the returned plan separately. Charge failures the full search allowance.
An expansion asks actions in their installed order until success or cap.
No unfinished calls between tasks. Exact comparison with replay from
the start and no access to the generator, state graph, distance oracle,
examples, free exploration or family name in the learner.

Use Random(194320) to shuffle 18 tasks of each of three families, as
one stream. Independent construction seeds 194400+100*family+replica,
zero based. Reset all world-specific handles after every problem.
Relabel action order independently each time. Generate goals by legal
walks with no immediate reversal where possible. Do not filter by
performance. Use an adjacent reachable alternative on return to start.

* Four reservoirs of distinct capacities from 5 through 18. Fill,
  empty or pour up to capacity. Start empty. Walk 12 transitions.
* Seven distinct objects on a shelf. Reverse a prefix of two through
  seven objects. Start in random order. Walk nine transitions.
* A 13 by 13 floor with independently blocked cells at probability 0.22.
  Start in the center with its four neighbors cleared. Four unit moves.
  Walk 36 transitions.

## One decision rule

The supplied machinery is duplicate-suppressing best-first search, integer
state and goal coordinates, basic scalar features, arithmetic expression
construction, and retrospective credit from a verified successful path.
Use the initial Manhattan rule. Compare frontier nodes expanded before
an already available node on the final path. Keep up to eight evenly
spaced contrasts per task, including indistinguishable cases. Keep past
facts and admitted expressions. An unsatisfied comparison is grounds
to generate new programs by combining available expressions with primitive
features using arithmetic, minimum and maximum. Admit a new priority
only on a strictly lower aggregate ordering loss. Bound expressions to
31 nodes and compare by loss, size and deterministic syntax order. No
problem family, action identity, raw coordinates, teacher path or test
score in that rule. Freeze implementation before measuring.

## Causal tests

For every newly admitted program P after job A, replay job B once with
the same contrasts, full expression library including P, action access,
tie ordering and budget. Replace only the active priority by its immediate
predecessor. Allow the same update after B, including reselecting P.
Also replay with a same-size sign reversal of P. A priority must change
at least one paid expansion. A win against an ablation that cannot
relearn does not qualify.

Count a two-change witness only on consecutive A, B, C with pairwise
different domains. Require successful live B, a distinct admitted Q
after B syntactically reusing P, a changed B decision, no Q admission
by either control on B, and successful live C. On C also remove only Q
at the same facts, keeping it available. Require strictly cheaper B and
C including plan execution than their matched controls, including C
continued from the P interventions on B. Report any weaker links
separately. Do not count expression depth or edits as causal stages.

Run fixed breadth-first, Manhattan, mismatched-coordinate, largest-error
and depth-plus-Manhattan priorities, and a learner limited to primitive
priorities with the same contrast mechanism. Full-stream promotion is
out of scope. Even a local witness is insufficient to claim a broad gain
if a direct policy matches the live solved count at lower bill. Report
failures, primitive calls, execution, priority and induction cost, wall
and CPU time, peak memory and diagnostic replays separately. Stop after
this one stream and its deterministic controls. Do not tune the learner
or task distribution on the outcomes. Seal reproducible receipts without
changing any earlier checkpoint.
