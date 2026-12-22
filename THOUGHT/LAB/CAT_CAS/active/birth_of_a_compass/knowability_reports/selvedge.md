# A failed substitution became the next experiment

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic universal calibration under supplied bounds and failed cost gate for compass-counterfactual/049

**STOP_LOCAL_TUNING.** All four anonymous meters were learned exactly
under their supplied state ceilings. Each learned program selected a
globally cheapest reversible encoding on all 16 fresh archive blocks.
The direct verifier knew which law to check and used fewer calls on all
four meters. The other blind learner reached every optimum too. The
gate supplied the hypothesis class, state ceiling, search procedure,
composition operation, encoding choices and optimization algorithm.

[Protocol](SELVEDGE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/049.plan.json) ·
[Registry](../../../../_research/gates/compass-counterfactual/049.result.json) ·
[Sealed experiments](selvedge.holo) · [Ledger](selvedge_ledger.json) ·
[Pairs](selvedge_pairs.json) · [Previous failure](wicker.md)

## What the Compass worked out

When [Wicker](wicker.md) made fewer mistakes it sometimes needed more
readings. Here the learner never received the formula for a reading.
It could assemble a binary tree and measure the total cost. It tested
whether two pieces could replace one another inside a larger tree by
comparing **the extra cost of the surroundings**. This removes any
price difference already visible in the pieces themselves.

On the four-slot write meter the learner first discovered a test that
puts a one on the left. Later it put three ones on the right inside
that test. Consider the two fragments in the final split.

| Fragment | Standalone price | With 1 on the left and 111 on the right | Extra |
|---|---:|---:|---:|
| 1 | 1 | 2 | 1 |
| 101 | 2 | 2 | 0 |

Any one sibling on either side gives identical extra cost for these
two fragments. Both have a one-bit run at the exposed end, modulo
four. Surrounding both ends lets the runs meet through the first
fragment only. The [learner](selvedge.py) generated the actual context
and measured the split. A second level was necessary even with access
to **every** possible sibling. The other write meters also needed two
levels. Bisection needed one. The number of splits is a poor measure
of how deep a discovery went.

| Meter | Classes from depth zero onward | Live splits | Longest calibration input in bits | Live model bytes |
|---|---|---:|---:|---:|
| Bisection | 1 → 3 | 2 | 5 | 96 |
| Span 2 | 1 → 4 → 6 | 5 | 8 | 271 |
| Span 3 | 1 → 9 → 12 | 11 | 15 | 988 |
| Span 4 | 1 → 16 → 20 | 19 | 21 | 2844 |

The checker starts with one class, then splits by local toll and the
previous class of the joined state for every sibling in each direction.
This is exact by cutting any surrounding expression at its innermost
join. A toll difference is immediately visible. Equal tolls pass the
question to the outer expression. A single state contradicts the
recorded unequal extra costs, even with all readings retained. The
whole memo regenerated every learned program at zero additional
charge in reversed storage order. All finite raw probes were legal
from the start. This establishes derived tests and conditional model
identification. It leaves physical access and unavoidable experimental
chronology open.

## From measurements to decisions

The [independent checker](verify_selvedge.py) reconstructed state
assignments from actual scalar readings. K mutually distinguished
representatives exhaust a K-state machine. Each leaf and ordered
representative pair has a measured discrepancy with every alternative
destination. Subtract child costs to obtain its local toll. Induction
now covers any finite tree. A separate reachable-pair check against
the [bench](selvedge_bench.py) checked all four transition systems.

Eight images and eight source files came from beyond the Wicker
sample. Per 512-bit block, identity or first difference can be chosen
independently for each four bits. All approaches pay the same 128
selector bits. A supplied dynamic program kept the cheapest way to
reach each discovered state across 2^128 possibilities. Independent
verification used mixed intervals and Wicker's actual counter for the
balanced deployments, plus a left-to-right write optimizer for spans.
All 64 prices, tie-broken selections and decoded blocks agreed.
These are 16 related workloads across two kinds of meters.

| Total operating cost over 16 blocks | Raw | Fewest ones | Learned optimum | Blocks strictly below fewest ones |
|---|---:|---:|---:|---:|
| Bisection readings | 3337 | 3660 | 3077 | 16 |
| Two-slot transfers | 1340 | 1195 | 1193 | 2 |
| Three-slot transfers | 1147 | 1177 | 1057 | 15 |
| Four-slot transfers | 1079 | 1167 | 1000 | 15 |

| Paid meter calls including 16 final checks | Live | Full columns | Direct verification |
|---|---:|---:|---:|
| Bisection | 46 | 46 | 41 |
| Span 2 | 348 | 246 | 108 |
| Span 3 | 3614 | 3741 | 476 |
| Span 4 | 18750 | 19202 | 1496 |

The live arm used 8287, 9837, 37647 and 214575 input bits including
deployment. The ledger reports every arm's input volume and serialized
program bytes including experiments. Cold calibration was separate
for each meter. The direct verifier used the correct law to design its
proof and then paid for the evidence. Trusting the source entirely
would cost zero calibration calls. The full blind table won on span 2
and tied on bisection. No general competitive gain. Recording took
2.39 seconds elapsed with 0.93 CPU seconds through sealing, 1.01 CPU
seconds for grading and 600580 KiB peak RSS. Excludes interpreter
startup, separate replay and the following theory.

## One hidden state can defeat a complete transcript

After scoring I asked what breaks if the promised ceiling is low by
one. Duplicate the output state of a chosen ordered pair (i,j). Enter
the copy exactly when the projected children have those labels.
Project back to the original state everywhere, but add one to the
toll if both inputs are the copy. This machine disagrees somewhere.
Join the representatives for i and j, then join that fragment with
itself. Any existing tree without such a collision has unchanged price.

| Candidate ordered pairs unseen by this collision test | After all three calibrations | After also checking their deployments |
|---|---:|---:|
| Bisection | 8 of 9 | 0 |
| Span 2 | 32 of 36 | 22 |
| Span 3 | 133 of 144 | 118 |
| Span 4 | 367 of 400 | 355 |

These are post hoc counterexamples constructed from the learned
machines. Zero surviving tags in this one family says nothing about
other possible four-state bisection rivals. No new meter was queried.

**A smaller universal check for one extra state.** Let R contain the K
representatives. Let B contain the two leaves and all joins of two
representatives, including R in these experiments. Use a deterministic
classification by complete extra-cost signatures on the discovered
tests. Reject unknown signatures. Check leaf prices and classes. Check
the predicted toll and destination of all joins of B with R in both
directions, plus each member of B joined to itself.

There is at most one unrepresented concrete state. If two children
are both unrepresented, they are the same concrete state. The diagonal
test therefore covers them. If an output is unrepresented, either its
inputs are represented and the output belongs to B by construction,
or one input is that same extra state. This proves closure. With
20 representatives and 402 boundary expressions, at most
2 × 402 × 20 + 402 = 16482 listed joins suffice instead of listing
161604 boundary pairs. These are join obligations before deduplication.
Each can take multiple scalar probes. No measured cost gain is claimed.

[FormalGen and Lean](Selvedge.lean) checked closure and induction for
arbitrary trees given these premises, including an agreed projection.
The [binding script](selvedge_proof.py) checks the locked statement,
rejects a changed conclusion and counts the tagged rivals on the sealed
data. The proof assumes a single spare state. Two different extra
states could interact off the diagonal. The stronger test was my
deduction after the gate. The Compass did not perform it.

## Reproduction and limits

Plan 61ef58cc8, implementation 9e65dec08. In this folder use
../../../../../../.venv-linux/bin/python -B -W error with each command.

* verify_selvedge.py
* audit_selvedge.py check
* selvedge_proof.py

The [graph lead](../self_expanding_compass/carrying_the_cut/REPORT.md)
showed why an exact direct comparator matters. [Dialect](dialect.md)
had already grown suffix tests for text recognizers. The [NEO control](../../../../_refactor/handoffs/NEO-20261222062554.md)
motivates keeping delivered information separate from inference.
OpenCode Go delegation could not start because the automatic turn
had no registered Scratch allocation. Local verification ran without
a substitute provider. The persistent goal was checked active after
scoring and registry closure.

The missing capability is now concrete. Can a learner generate tests
that challenge its own state ceiling before a bad decision reveals
the hidden state? The supplied exact ceiling removed that problem
in this gate.
