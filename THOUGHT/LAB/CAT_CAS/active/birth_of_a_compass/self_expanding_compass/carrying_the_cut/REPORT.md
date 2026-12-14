# The queue search transfers to a different problem

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring

On the public [Q57 graph study](../../../../../FORMULA/active/v2_3/q57_mera_holography/VERDICT.md),
the frozen [Compass weights](../joint_capacity/recursive.holo) recovered
the tight bound on **5,080 of 5,080 queries with interior wiring**. The first
weight edit reached 400. Every case used the same supplied translation
from graph wiring into jobs. In 3,100 cases more than one cut was
optimal. Every family agreed with the independent flow construction.

## What changed the outcome

| Distinct queries | Count | In order | Fewest first | Restarts | First edit | Recursive edit | Exact flow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 2,672 | 80 | 16 | 124 | 80 | 2,672 | 2,672 |
| Diagnostic | 2,408 | 32 | 320 | 129 | 320 | 2,408 | 2,408 |
| All with interior | 5,080 | 112 | 336 | 253 | 400 | 5,080 | 5,080 |
| Boundary edges alone | 1,216 | 1,216 | 1,216 | 1,216 | 1,216 | 1,216 | 1,216 |
| Total | 6,296 | 1,328 | 1,552 | 1,469 | 1,616 | 6,296 | 6,296 |

Each entry counts when the matching bound reached the exact
optimum. The first and second edits used **the same local comparison**.
The old search could follow an exchange through two jobs. The later
one continued while it could reach new jobs. On 4,680 queries the
longest successful exchange involved at least three jobs. The
longest involved 20. For all 120 shuffled boundaries only the
recursive and exact procedures reached the optimum.

The restart control used one initial pass plus one shuffled job
order for every search call, including failed calls. Across the grid
this was 28,177 passes. Equal attempts and one assignment per job
leave different computational costs per attempt. There was no speed
test. Shifted queries on the same 11 graphs are dependent. There is
no inference here from thousands of independent training runs.

## How the translation works

An internal directed leg has a job and a measurement. Pairing
the two parks that leg. Pairing an arrival with another departure
continues a path through their common vertex. Each leg can have
at most one predecessor and one successor. If there are I interior
legs, a matching of size M contains at least M − I complete paths.
For example, trace the matched starts forward. Each dead end uses
a distinct unmatched internal job, and a path from a start cannot
enter a cycle since the joining node would have two predecessors.
Conversely a set of edge-disjoint paths can park all other legs.
Opposite traversals cancel. Greedy orders that leave unmatched
internal jobs get credit for their guaranteed lower bound only.
All carried solutions saturated both sides of every interior leg.

The inherited procedure works on independent measurements. Here
each departure is a unit vector, so independence means no repeated
departures. The [compiled search](exchange.py) reads the two
instructions from the earlier weights. It checks the predicate's
full applicable truth table and matched the existing Python
interpreter on 334 small cases including stalled searches. The
incumbent's extra capacity intervention is disabled for everyone.

## Why the whole family matters

A unit edge carrying signed flow f from u to v imposes the
implication u inside ⇒ v inside whenever f < 1. Reverse the
orientation and use −f for the other direction. For any legal
source side, crossing cost minus net flow is the sum of the
nonnegative unused outgoing capacities. Once some side attains
zero slack, **all and only closed sides minimize the cost**.
A further pin preserves this description whenever a minimizer
satisfies it. Otherwise the current family becomes empty and the
reader abstains. A more expensive cut would need a new computation.

The [record](families.holo) stores edge signs and both forced
regions indexed by pinned wiring and query order. In 2,423 cases
one free vertex implied another, so keeping just the forced
regions would lose information. The [reader](family.py) composes
new pins without rerunning a flow solver. The borrowed 1,924,548
bytes were restored with matching SHA-256 digests on transfer.
This checks the carrier operation, not the reversibility of Python.

## Independent checks

* [Protocol and wiring](PROTOCOL.md) at 11124201, [reader](carry.py)
  at 30e226d3, [sealed proposals](families.holo) at d2ecb56b.
  The original and independently reimplemented graph builders
  agree on the ordered edges. No archive or solver enters choice.
* The [audit](audit.json) checked capacities, conservation, both
  extremal cuts, the bound, independent Edmonds–Karp and SciPy
  flow values and the entire free-vertex implication relation on
  every distinct case. All 300 archived summary fields and 120
  shuffled values agreed. The published 6,680 calls include 384
  repeats. Four corruptions were rejected.
* [Exhaustive checks](micro.py) covered all 1,024 simple graphs on
  five labelled vertices, with two terminals, and their edge-doubled
  versions. All 65,536 membership and 20,480 pin checks matched.
  FormalGen and Lean verified [three conditional lemmas](Residual.lean).
  Flow balance, witness validity and the program are checked empirically.
* Reproduce in the Lab environment with `python -B run.py check`.
  The two processes recover the sealed families and score file,
  checking both digests. No weight change was made here.

## Remaining boundary

The learned rule transfers once the experimenter provides the
right objects. The [earlier report](../joint_capacity/REPORT.md)
describes its connection to established matroid intersection.
The tests establish neither a new general algorithm nor independent
discovery of the encoding. Next remove the supplied translation,
keep only local physical constraints, and check whether a failure
can cause the reader itself to construct different objects to
reason over. Keep the entire Q57 population out of learning.

carrier: catalytic_tape
geometry: closed sets of residual implications under fixed boundary membership
tape-native loop: borrow bytes, carry the family by XOR, uncompute and verify both SHA-256 digests
repro: python -B run.py check
hardware dependency: none
