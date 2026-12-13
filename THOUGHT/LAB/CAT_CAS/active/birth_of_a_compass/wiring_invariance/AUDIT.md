# Checking the wiring guarantees

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

[Results](README.md) - [Protocol](PROTOCOL.md) - [Data](results.json) -
[Lean verification](proof.json)

The baseline is the eight-family joint policy in
[blind deployment](../blind_deployment/README.md), revision `afc52248`.
New randomized local alphabets are checked against a separate enumeration
by balanced splits. The policy digest includes the old guessing controls
to match the prior record. The controller receives the calibrated set
and local coordinate conventions. Raw verification charts are used to
simulate the instruments. [Replay](traces.py) enforces the same original
placement for the three modified controllers. The full identification
control has its own placement.

## What the kernel verifies

[Switching.lean](Switching.lean) follows the pinned
[Action.lean](../blind_deployment/Action.lean) in one compiler input.
[FormalGen](proof.py) checks all 18 earlier theorems and seven additions,
including the list of permitted axioms. The bit search and the eight-family
counts were checked separately in code.

1. `lockstep` follows a deterministic policy for a fixed label and
   inversion schedule. If all constant wirings have the same transcript,
   the first answer must agree under every wiring. The same premise
   holds for the common child. Induction allows any sequence of choices.
   `stable` transfers correctness to changing wiring.
2. `realizable` turns a successful stock-limited policy into the earlier
   two-setting game. A live setting has one plus the remaining error
   allowance. A contradicted reply reduces it by one. `embed` permits
   a fixed choice of wiring per receiver, a special case of switching.
3. `outside` uses this freedom twice. Suppose two families i and j
   have overlapping sets of possible letters at every observer other
   than i and j. Pick a common letter separately for each such observer
   and choose wirings realizing it for i and for j. These two assembled
   observation rows agree at every outside observer. The earlier
   [conflict argument](../blind_deployment/AUDIT.md) requires more than
   2f+1 copies at i or j. Different receivers may need different wirings.
4. `distance` and `recover` check the arithmetic and the decision to
   use a noiseless controller, under the count and budget assumptions
   explained below.

Lean indexes inversions by step. The experiments use named copies.
Every copy is single-use. For a given step schedule, pick a reference
wiring and mark exactly the copies inverted on its path. The same marked
copies generate the same reference transcript. If the named-copy
guarantee holds, all other wirings have the same path and hence invert
at those very steps. The reverse implication uses the steps at which
the marked copies are queried on a reference path. Unqueried copies
have no effect. This identification uses determinism.

## No eight-answer calibration can handle switching at minimum stock

Each family alone needs 2f+1 copies by `Action.demand`. In any one
wiring its four disjoint sibling pairs must each receive at least one
extra, by `outside` applied within that wiring. At 12+16f total this
forces four families with 2f+1 copies and four with 2f+2. Call the
former low. Every pair of low families needs an outside receiver
with disjoint supports. This necessary test is independent of f.

[The search](mobile.py) uses the earlier static filter followed by the
disjointness test. A separate verifier instead starts with all 70 choices
of four low families. For each family pair, if every outside receiver
has intersecting supports, eliminate all choices containing that pair.
The verifier checks the following facts.

* Each of the 35 top splits contains nine wirings. All 1,260 pairs
  inside these groups fail for every bank. With d questions remaining,
  more than 2^d wirings in one group force failure.
* An early stop must be impossible at every recorded losing node.
  Every nonconstant binary predicate of the three frequencies is an
  equality test or its complement. At each node, check a losing child
  for every such split. The root at depth eight is among 3,503 losing
  nodes with 252,455 informative questions checked.
* Every calibration set is the intersection of the conditions along
  its path. Verify that each proposed renaming is a permutation and
  reconstruct the entire set from its renamed cell supports. This
  validates the use of symmetry at 61,958 sets. Arbitrary subsets do
  not have this guarantee.

Even the necessary condition fails. Fault equality implies switching
correctness by `stable`, so both requirements fail. For the original
tree the verifier also identifies the five leaves requiring a split.
[The repair](traces.py) keeps all other leaves and selects the first
test splitting each difficult one into singletons or the verified
two-wiring type. Calibration uses at most nine questions.

## Why ten deployment replies fail for clean equality

For each question, all rows still possible without error for any one
setting must agree. Otherwise two clean runs split immediately. Under
this restriction all wirings of such a setting are still possible by
induction. For equality under every named fault the analogous restriction
covers every live setting. [The constructor](wire.py) adds the appropriate
test to the pinned Rust question loop in memory.

[Independent Python search](game.py) builds row supports directly from
the tables. At a reply with honest support H, update the clean and live
sets C and L to C intersect H and C union (L intersect H). For fixed
wiring each row specifies a setting and wiring. For switching there is
one row per setting and both honest supports may contain it. A question
with an honest branch retaining all live rows can be omitted. That branch
would have the same beliefs with one fewer copy.

Use the individual demand and outside conflicts to check remaining stock.
A distinct clean label requires at least d+1 strings with d replies left.
Take an honest path and one inversion at each position, padding early
leaves with dummy replies. Each inversion first differs at its own
position. A label viable only after an error needs one string. Count
different wirings of the same label just once. Exceeding 2^d rules out
the state. The search tests every remaining binary partition up to
complement. It evaluates both children for a winning question.

[Reduction to small subsets](bounds.py) works because any successful
policy also works for every subset of its wirings.

* Relabel one wiring to number zero. All 40,320 permutations give 315
  possible images with 128 renamings each. The remaining wiring of a
  pair has 15 types under renamings fixing zero. Exclude 13 types at
  ten replies. Grant both remaining types even without a witness.
* Among the 12,600 granted pairs, there are 752 triangles containing
  zero, in 15 types. Exclude all 15. A terminal set has at most two
  wirings, and a pair must belong to the granted list.
* The rejections cover 1,960 choices of four low families, with 621
  representatives under symmetries of the complete tables. Eighteen
  survive the initial Python stock test and are independently rejected
  by Rust. Python examines 144,931 states and 5,241,953 splits after
  pruning. Recheck the calibration lower bound with the earlier
  [independent verifier](../blind_deployment/limits.py) on the granted
  pairs. It rejects eight calibration answers in 36 nodes and 2,196
  informative questions. The eleven-reply constructive replay closes
  the gap.
* As a follow-up, switching on the retained pair type fails in nine
  replies. The label-only search covers all 70 placements in 15 orbits
  and 45,445 states. Ten suffice by replay of the equality controller.
  The [converse witness](converse.py) deliberately prefers questions
  that let a live setting give either honest answer in the final six
  levels. A separate decoder checks stock, depth, reachable labels and
  forced predictions on both sides. Of 179 questions, 43 are sensitive
  to the wiring. The converse fails for individual policies even when
  their minimum worst-case costs agree on this pair.

## A construction for all fault allowances

This extension and the selective repair are follow-ups to the
one-fault protocol. Subtract two copies per family from the original
bank. [A 12-copy noiseless policy](layers.py) exists on each repaired
endpoint and uses at most five replies. At each step require a single
honest prediction across all wirings of each live setting. Replay from
the charts checks all 5,040 setting and wiring combinations.

For allowance f add f layers. Each layer asks once at each of the 16
private settings whether its own family sees that private letter.
This adds two copies per family per layer. Only the true setting gives
a positive bit in a clean layer, independently of the wiring. Ask the
16f marker questions first.

Let T count positive replies, and let h(x) count positives among the
f questions dedicated to setting x. Then the discrepancy from the
ideal marker pattern is

$$
D(x) = (f-h(x)) + (T-h(x)).
$$

The first term counts missed positives and the second counts extra
positives. For distinct x and y, h(x)+h(y) is at most T. Thus
D(x)+D(y) is at least 2f. If any candidate has discrepancy below f,
it is the unique one within budget, so stop. Otherwise the true
candidate has discrepancy exactly f. All errors are spent and the
12-copy base policy suffices. The same named faults yield identical
marker replies and the same stopping decision. Any fallback is clean.

The program enumerates every marker flip set of size at most f through
f = 3 for all 16 labels. The marker test and base test are factored,
since the markers have identical meaning in every wiring. The upper
bound proves sufficiency of the inventory for arbitrary f. Its reply
count is not claimed optimal.

## Evidence boundaries

The trial uses 1,656 restored loans on the catalytic tape plus the
separate registration receipt. Program packets and anonymous charts
pass through the tape. Calibration search, decision search and Lean
use ordinary host computation. The [tests](test_wiring.py) include
impossible stock, corrupted programs, changing histories, a known
quartet and marker ties. `results.json` stores endpoint rows in order
of calibration depth, number of wirings, worst deployment depth and
endpoint count. Recovery and measurement assume the interface in
[the report](README.md).

carrier: catalytic_tape
geometry: equivalent observations, hidden wiring changes and fault-tolerant actions
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
