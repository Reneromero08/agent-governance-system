# A signal crossed three layers. More broadcast time cannot separate identical branches.

FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_grove.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic channel proof and stopped transfer comparison for compass-counterfactual/051

**STOP_LOCAL_TUNING.** Four syntax trees contained an identity that
the Compass transferred at the earliest possible round through three
necessary signals. A simple balancing rule did that on five trees
and won the syntax comparison. No policy met the depth condition on
the JSON records. Even a perfect unlimited-width broadcast protocol
would have missed the competitive margin there.

[Protocol](GROVE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/051.plan.json) ·
[Registry](../../../../_research/gates/compass-counterfactual/051.result.json) ·
[Decisions](grove.holo) · [Ledger](grove_ledger.json) · [Prices](grove_pairs.json)

## An experiment the receiver could not yet perform

[The preceding study](pleat.md) found tests that were always legal,
including one the learner had overlooked. Here two views of a real
file have independent handle orders. An experiment can send one bit
per node based on its record. A node has to send the same bit to
all its neighbors. It initially knows only its type, root flag and
child count. It receives its parent's bit and an ordered list of child
bits. It cannot see its own position among siblings.

In [policy_dp.py](../studies/cooperation/checking_replay/policy_dp.py) the following pairs
are indexed by zero-based AST preorder for audit only. The learner
saw neither the indices nor the tree. In both views a discovery at
one pair enabled the next pair to send different signals.

| Round | Senders | Bits | Receivers newly distinguished |
|---|---|---|---|
| 1 | BinOp 330 and comprehension 359 | 1, 0 | Call 334 and 370 |
| 2 | Call 334 and 370 | 1, 0 | GeneratorExp 337 and 373 |
| 3 | GeneratorExp 337 and 373 | 0, 1 | Subscript 338 and 374 |

Subscript 338 became unique. At each step the two receivers had
identical earlier records even allowing every node to send its entire
record. Only the parent could distinguish them that round. Suppressing
that latest parent receipt leaves the pair indistinguishable with all
other receipts and earlier evidence kept. This statement concerns
equivariant identification in this interface. Omitting a line from
a stored log after solving the problem cannot erase knowledge.

To check the lower bound, start with the initial labels and append the
full previous labels of all neighbors at each round. Any allowed bit
history is a function of these labels by induction. Thus no faster
code can move this particular distinction farther in a round. This
does not make the chosen program uniquely necessary. Every decision
recompiled from the saved evidence. A simpler policy reached depth
six on a different pair.

## What the learner controlled

The [generator](grove.py) saw a histogram of current records. A
child slot and a potential child are compatible exactly when the
emitted words at both ends agree with the other end's received word.
It matched endpoints inside these groups to generate 12 possible
wirings. These preserve the traffic and can contain cycles. They
are a model of possible channel connections, with no exact probability
claim about trees. The learner tried 24 broadcast predicates on those
wirings and chose one by predicted singleton count, then unresolved
pairs. Only that one was sent. Its real consequences changed both
the next legal predicates and the next wiring hypotheses.

I supplied the match generator, six kinds of candidate codes, objective,
feedback protocol and ten-round horizon. The Compass instantiated and
selected predicates, including new distinctions unavailable at earlier
rounds. It had no facility for changing the physical broadcast rule.
No neural training. [The graph's decision study](../../../../_refactor/DECISION_PROBE.md)
motivated scoring actual correspondence. The [board](../../../../_refactor/handoffs/COMPASS-20261222065409.md)
flagged the cost of failing to use a known test in a different context.

## Competitive result

Each correct unique match earns one point each round it is available.
The denominator counts all vertices over ten rounds, excluding round
zero. No incorrect match and no match to cyclically shifted truth were
found. These are relabeled copies of the same tree. The test does not
address independently trained representations or different source trees.

| Correct vertex-rounds | Syntax out of 135120 | Records out of 34520 |
|---|---:|---:|
| 12 wiring forecasts | 44245 | 1393 |
| One wiring forecast | 43294 | 1386 |
| Random | 40315 | 1374 |
| Balance population | 42307 | 1329 |
| Balance child sockets | 44340 | 1353 |
| Balance latest split | 25536 | 1012 |
| Fixed digits | 23544 | 1289 |
| Balance joint history | 32230 | 1326 |
| Full messages, outside budget | 76998 | 1462 |

The live margins were −0.070 and +0.020 percentage points against
the respective best rivals. Both missed the registered +1. On the
records panel, 1462 minus 1386 leaves only 76 possible points of
improvement, or 0.220 percentage points. That ceiling was unknown
before exposing the hidden topology. Each policy had 539840 directed
bit deliveries on syntax and 137440 on records across both views.
The public histograms and comparison of final records were free.
The live decision tables used 51960 and 3233 bits per view before
framing. These totals count one code bit per current class in fixed
order and omit record storage. The two views retain their entire
traffic. The [seal](grove.holo) includes all arms and forecast scores.

CPU seconds in the recording process for the two views, excluding
archive parsing, were 10.48 and 2.99 live, 2.30 and 0.45 for one
wiring, 1.48 and 0.17 for socket balance. End-to-end recording and
grading took 54.51 s elapsed, 25.48 CPU seconds through seal, 15.35
for verification and grading, 600580 KiB peak RSS. No speed claim.
Separate replay and the following theory are outside those figures.

## Exact permanent obstruction and the minimum change

After the gate I derived a stronger ceiling. Give each vertex a type
consisting of its initial label and the **ordered sequence** of its
children's recursively computed types. Two nodes can be distinguished
by unrestricted rounds of uniform broadcasting exactly when their
root-to-node sequences of these types differ.

* Equal sequences give equal labels, equivalent parents if present,
  and children with equal sequences in corresponding slots. Induction
  keeps every future record equal.
* In the other direction, first compute the downward types from the
  leaves. Then broadcast the ancestral sequence from the root. Finite
  messages can be serialized with a public schedule. Time and message
  width are unrestricted for this statement.

The [checker](grove_proof.py) recomputed both the static sequences
and the stable partition on every tree. They agreed exactly.

| Family | Nodes | Live matches at ten | Ever identifiable | Indistinguishable even at convergence |
|---|---:|---:|---:|---:|
| Syntax | 13512 | 8083 | 8738 | 4774 |
| Records | 3452 | 148 | 148 | 3304 |

**Change one channel assumption.** Let a parent additionally flip
its default broadcast on selected child ports. Charge one for each
child and round receiving a flipped bit. Keep deterministic record-based
control, no vertex addresses or private randomness. Allow unlimited
ordinary rounds. The exact minimum number of flips per tree view for
complete identification is

    sum over parents of (child count minus number of distinct child types).

For a group of r identical sibling branches, if two copies never get a
different input from the parent default, their entire internal executions
coincide. Even their internal port choices coincide because the initial
branches, public information and inputs agree. At least r−1 distinct
child edges therefore need a flip. Groups have disjoint incoming edges.

Conversely, compute the downward types with uniform broadcasts. Within
each equal group use the existing child order to assign occurrence
ranks from zero. During a public tagging phase send zero by default.
Rank zero stays dark. Pulse every positive rank once at its own time.
Each child now has its type and occurrence rank. A parent's unique
path together with this pair identifies a child. Ordinary downward
broadcast completes the construction. Public timing can use the
largest child count. This trades time for the minimum number of flips.

The static construction yields 1374 flips across the 16 syntax trees
and 2393 across the 16 records in one view each. The largest repeated
groups were 15 and 114. [FormalGen and Lean](Grove.lean) verified
identical branch evolution under equal inputs, pulse separation and
one-use timing. The reduction to identical branches and summing the
bound are mathematical arguments above. The script also checked
uniqueness of every constructed path. This is my post hoc alternative
under a richer interface. It was never used for scoring and the Compass
did not invent it. If children knew their own slots for free, a parent
with two identical leaves would already contradict this flip bound.

## Replay

Plan 81d8bf8c4 and implementation 90db86cd6 preceded collection.
Beside this file use ../../../../../../.venv-linux/bin/python -B -W error
with each of the following.

* [verify_grove.py](verify_grove.py)
* [audit_grove.py check](audit_grove.py)
* [grove_proof.py](grove_proof.py)

The active tracker was checked after scoring and registry closure.
OpenCode Go could not start because managed Scratch did not recognize
the automatic continuation. Verification used no other delegate.
The open question is whether the learner can discover where a change
in the channel itself is necessary and synthesize the new operation
without receiving sibling types, the tagging strategy or the formula.
