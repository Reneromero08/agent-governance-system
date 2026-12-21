# Hinge | Knowing what is possible and knowing how to do it

FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B audit_hinge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic constructive theorem, exact census and post-run scaling analysis

[Goal](GROWTH_TEST.md) · [Protocol](HINGE_TEST.md) 14646cad7 ·
[Learner](hinge.py), [driver](audit_hinge.py) and [oracle](hinge_check.py)
37d9a72b8 · [Saved programs](hinge.holo) · [Trials](hinge_cases.json)

**Eight cells agree on every job they can do. There is a three-row
repair each can do, yet no single circuit works on all eight. One more
experiment tells the controller which circuit to build.** The distinction
persists as the cell grows. For a family of 1,025-vote cells the language
is known immediately, a common compiler needs four adaptive readings
in the worst case, and identification needs ten.

## A concrete ambiguity

Write gate inputs as (a,b,c,d), with a the low bit of the integer mask.
Learn that masks 1 and 14 give zero, and 7, 11 and 13 give one.
By monotonicity a must be on for a positive result. With a on,
two or more of the other inputs suffice. What happens with exactly
one of them remains unknown. There are eight possible tables.

The task is to output one on (g,x,y) = (1,1,0) or (1,0,1), and zero
on (1,0,0). Ask the gate for the value at mask 3, or (1,1,0,0).

| Reply | Wiring that works for every remaining cell |
|---|---|
| 0 | (g,g,x,y) |
| 1 | (g,x,y,y) |

The [counterexample replay](hinge_scale.py) enumerates even arbitrarily
deep shared wiring on the least and greatest possible cells together.
Closure gives 13 reachable pairs of output columns. The requested pair
is absent. The two new wirings each work in all four surviving worlds.
These five initial readings form a post-run witness. The frozen planner
avoided this ambiguous state.

## What the learner derived

Start with the recovered Clasp cell's truth bits, stripped of its
previous rules. The replacement is any monotone unanimous four-input
Boolean cell. Use projections, repeated wires and arbitrary finite
acyclic compositions. Each calibration reads one truth bit. Commit
before seeing the repair jobs. Multiple candidate worlds must use the
same instructions. The learner can subsequently ask for single-bit
measurements about the hidden sensor row using these same circuits.

For a desired bit b, call a subset of ports tolerable if the cell still
returns b when those ports disagree and every other port agrees.
Monotonicity means fewer disagreements also work. The learner searches
for a list of rows whose tolerable port sets together cover every port.
It retains minimal counts of positive and negative rows and a way of
assigning each port to one of those rows. Four rows suffice to witness
any cover because each retained row can contribute a new port.

This gives an exact constructive test on arbitrarily many rows.

1. If a sensor column agrees with the task, use it.
2. If no cover fits the row counts, each possible last gate must have
   a child that already solves the entire task. Otherwise, each child
   fails somewhere and their failure masks would constitute a cover.
   Following a successful child down to a projection gives a contradiction.
3. If a cover fits, distribute rows of each participating sign into
   nonempty groups. For each port build a child on the rows remaining
   after dropping its assigned group. A row outside every dropped group
   must be right on all ports. A grouped row can be wrong only on its
   designated tolerable set. One application of the gate therefore joins
   the children. A failed subproblem is an obstruction for the full goal.

A partial calibration of a monotone table leaves a least and a greatest
compatible table. Every fixed circuit is monotone in the table itself.
So test positive rows against the least table and negative rows against
the greatest. The same construction then decides **uniform** synthesis.
To distinguish two different minimal count profiles, use a target with
counts admitted by just one and supply every other column as sensors.
All proper restrictions have a projection. Thus different profiles
really do mean different capabilities. We checked all 55 class pairs.

This algorithm receives no Clasp rank, controlling port, common-sensor
rule or prewritten combining gate. I supplied the disagreement-mask
language, induction, minimax planner and partition search. The learner
derived the actual prohibitions and wiring rules, selected calibration
queries, assembled repair programs and decided when to measure a mode.
The simulator enumerated all possible replacement cells as alternative
worlds. It did not train across 166 successive devices. The Clasp
example seeds a rule cache. There is no demonstrated benefit from its
prior over deriving the same rules from scratch.

## Calibration census

| Stop when | Worst calls | Sum on 166 cells | Terminal regions |
|---|---:|---:|---:|
| Exact table known | 10 | 1,268 | 166 |
| Attainable jobs known | 10 | 1,118 | 100 |
| Common compiler guaranteed | 10 | 1,118 | 100 |
| Fixed list, no adaptation | 14 | 2,324 | 166 |

At each state minimize worst depth and break ties by total in the
recursively selected subtrees, then by input index. No global mean
optimality claim. The common compiler used fewer calls than the table
tree on 98 cells, the same on 56 and more on 12. Every one of the
14 nonpublic positions individually distinguishes some neighboring
pair of different languages. A fixed list must include all of them.

The full census has 7,246 possible partial-information intervals. Of
500 with a single attainable language, eight have no uniform compiler
for that language. The frozen language-only tree encountered none of
the eight. Its transcripts differed from the uniform tree on 104 cells
despite equal aggregate costs. In the uniform tree, 64 terminal regions
were singletons and 36 retained ambiguity. Eleven distinct languages
sufficed for the census.

## How much was causal?

Changing a reply changed the immediately following choice or ended
calibration on 74 of 98 internal child edges. On 58 the alternative
subtree never asked that question. For example the true table 0xe8e0
led to assays 3, 5, **10, 11, 6, 4, 9**, 12. Each of the four links
in bold survives that sibling check.

The [alternative strategy audit](hinge_links.py) reconstructed the
worst-case optima independently from port products. Each of the 58
questions was required somewhere on the factual branch by two worlds
differing only at that bit. On 35 the sibling already determined its
answer. On 28 it was the only optimal next query. On eight it had
not been an optimal first choice before the parent. Four edges meet
all three extra conditions, with a maximum consecutive length of
**one**, exemplified by 6 to 14. This measures conditional priority.
The entire policy can be compiled in advance, so the depth does not
establish repeated invention of new search strategies.

## Turning failed repairs into questions

A failed construction yields a subset of rows that cannot be served
together without more information. If a branch cannot solve that
subset in the remaining budget, the proposed measurement must split
it. If the probe itself cannot be built, exclude every partition that
agrees with the failing assignment there. Repeat on the remaining
possible partitions. This generated 74,259 probe exclusions and
34,961 branch exclusions from 119,908 proposals across terminal regions.

The independent checker allowed every composable column and both
adaptive continuations. On all 10,624 mode tasks the generated
controllers matched the optimum. Depths zero through three occurred
1,698, 4,062, 4,512 and 352 times respectively. On the 2,158 larger
requests without additional mode readings, 356 had verified direct
circuits and 1,802 had independently checked impossibility witnesses.
Each of these counts weights each actual table once. Several tables
share the same committed program. This is an exact diagnostic with
a matching direct oracle, not a competitive optimization claim.

## Why the gap grows

In a separate post-run derivation, take a guard g and n voting ports.
The gate accepts if g is on and at most r votes are zero, for an
unknown 1 ≤ r < n. It can always compute conjunction by repeating one
input on every vote. If r is known it can compute g AND (x OR y).
These give exactly the monotone unanimous functions whose positive
rows share a sensor. Hence the attainable language is independent of r.

Suppose the remaining tolerances run from a to b. A common compiler
exists exactly when **b < 2a**.

* If so, put x on a votes, y on b+1−a votes, and g everywhere else
  including the guard. Either positive case loses at most a votes.
  With both off there are b+1 missing votes. This realizes guarded OR.
* Otherwise consider the three-row task above. The two positive rows
  can together excuse at most 2a vote ports and neither can excuse
  the guard. The negative row must excuse the guard, requiring at least
  b+1 votes to stay zero. At least one port therefore remains uncovered.
  The impossibility proof rules out any depth, including different
  circuits from the proposed construction.

The powers of two in 1 through n−1 must consequently occupy distinct
leaves. Intervals from each power through just before the next attain
the bound. Put K = floor(log2(n−1))+1. A calibration compares r with
a threshold, so K−1 fixed readings or ceil(log2 K) adaptive readings
are necessary and sufficient. Exact identification needs ceil(log2(n−1))
adaptive readings. The [scaling checker](hinge_scale.py) tested 120
intervals by independent mask products, checked an optimal recurrence
through 128 tolerances, then ran every tolerance through 1,024 with
all eight input combinations. Of 1,024 possible installations, 295
needed three replies and 729 needed four. I supplied this scaling
analysis and larger-port construction after the frozen run.

## Accounting and limits

The record includes 21,734 cached calibration decisions across three
objectives, 454,114 construction subgoals and 72,998 stored gates
including rejected proposals. Maximum 85 gates per recorded job.
Across all possible rows the small controllers used 77,639 mode
replies and 136,733 local calls. Direct large repairs took 593,352
local calls. Calibration restored a borrowed byte on every read.
The library occupies 13,508 bytes and the census 1,000,097 bytes.
The prior packet and its historical acquisition are separate.
Record CPU seconds were 0.151 planning, 0.004 calibrating, 0.008
archiving, 0.543 checking laws, 1.508 constructing, 4.917 verifying
and 0.025 sealing. Peak process RSS was 420,704 KiB on record and
72,704 on replay. Diagnostics outside the frozen trial are separate.

[Lean](Hinge.lean) checks the no-cover descent, the conditional merge,
the endpoint reduction under ordered answers and the arithmetic of
the two vote groups. It does not check the Python planner or prove
the full scaling statement. Odd parity of three ports breaks the
shrinking assumption. Complementary rows cannot both return one under
any composition of that operation, despite an apparent cover.

The remaining problem is how to learn the representation of tolerable
errors itself when the device need not preserve order.

## Replay from this directory

    python3 -B -W error audit_hinge.py check
    python3 -B -W error hinge_check.py
    python3 -B -W error hinge_links.py
    python3 -B -W error hinge_scale.py
    python3 -B -W error hinge_proof.py
