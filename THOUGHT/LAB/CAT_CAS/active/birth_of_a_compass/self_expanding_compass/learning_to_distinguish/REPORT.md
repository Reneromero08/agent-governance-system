# Reader 38 learns what to measure when its observations disagree

FRAME: bridge
CONSTRUCTION INPUTS: earlier paid replies, equality, a blank and one composable operation per row
VERIFICATION INPUTS: fresh rows, independent grades, matched controls, Lean and reversible weight replay
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs

**The observation changed twice.** Reader 38 learned a way to separate
rows that had exactly the same old description. When the operation it
used was later changed, a second search reconstructed it in two calls.
Both searches used supplied languages. A cheaper general search
strategy remains an open question.

## The failure that triggered the first change

[Reader 37](../learning_to_compose_proofs/REPORT.md) saw only repeated
symbols and blank positions. On its tenth and eleventh purchased replies,
the following rows both encoded as (1, 2, 3, 4, 5, 6).

| Actual row, shown only for explanation | Proper zero-sum group |
| --- | --- |
| 10, 13, 26, 23, 30, 20 | 13 XOR 26 XOR 23 is zero |
| 7, 18, 30, 28, 3, 20 | None |

[The replay](history38.py) exposes past paid answers in their original
order within each family, with newly randomized symbol names per row.
The archive contains 1,093 paid questions, 605 distinct old views and
21 views with incompatible labels. Even a lookup fitted in hindsight
must miss at least 33 answers using just that view. The first ten
replies triggered no request. The next reply supplied the first
contradiction. The complete archive was then used for fitting.
Contradictory labels on the very same input left no consistent program.
When access was denied the learner returned no program.

## The instruction it constructed

The [set-register grammar](sensor.py) provides a scan, a family of
opaque handles, union, repeated binary calls, equality, simple register
tests and Boolean reductions. It supplies no rank, modulus, graph
traversal or subset oracle. An explicit conflict detector requests the
channel. The learner cannot invent a physical sensor.

The first conflicting pair cut 34,560 candidates to 676. Four survived
the full archive. Selection used 684,527 calls for elimination plus
151,704 to compare survivors. The least expensive survivor used 27,658
calls across the archive and encoded as bytes 194 and 114.

1. Discard blanks, reverse the row and set one symbol aside.
2. Start with an empty set S. At each remaining symbol x, keep S, add
   x, and add every result obtained by combining an old member with x.
3. Reject on the first appearance of zero. Otherwise accept after a
   nonempty scan. An empty scan fails.

The set stores every distinct nonempty sum reachable from the symbols
seen so far. The target is a balanced row with no nonempty proper
zero-sum part. When a zero-sum part contains the reserved symbol, its
complement is another zero-sum part that avoids the symbol. One side
will therefore be visible. On the first row above, dropping 20 still
leaves the triple 13, 26, 23.

[FormalGen and Lean](Distinguish.lean) checked this argument for any
associative, commutative operation with an identity, a nonzero anchor
and a balanced input in normalized order. The proof uses a predicate
for set membership. Its seven statements include the subset invariant,
the early exit and correctness. The equivalence to the Python interpreter,
input normalization and black-box promises are tested or assumed at
the boundary. The proof does not verify the Python or neural runtime.

[Training](discovery38.holo) and [weights](reader38.holo) were frozen in
`afa5aa354` before grading. The new instruction was installed in 896
writable EIGEN_BUDDY parameters using three pooled views and 20 new
readings. The write preserved 784 protected readings to within 2e-14,
decoded all 38 prior programs and inverted byte for byte. This is a
symbolic discovery stored in the model. There was no new gradient fit
to labels in this run.

## What the new observation separates

[Fresh panels](panels38.holo) used the unchanged Reader 37 proposal
recipe and indices 300 through 331. None of these grades entered fitting.

| Family | Rows | Positive | Errors | Composition calls |
| --- | ---: | ---: | ---: | ---: |
| Five-input binary shifts | 2,313 | 1,870 | 0 | 15,258 |
| Seven-vertex graphs | 2,244 | 1,297 | 0 | 62,133 |
| Clocks modulo eight | 2,373 | 916 | 0 | 10,701 |
| Total | 6,930 | 4,083 | 0 | 88,092 |

All 6,930 repetitions with fresh handles, reordered positions and new
blanks also passed. The old view alone imposes at least 355 errors on
these rows. The earlier 35 conflict pairs also passed as development
replays. Independent graders used rank, graph traversal or modular counts.

[Stronger controls](pairs38.holo) presented 72 balanced pairs on 10,
12 and 14 symbols in products of cyclic groups of orders 2, 3 and 6.
For each pair the complete equality record of **all single calls on
original symbols, including zero**, is identical, but the labels differ.
The two sides require iterating the operation. The program separated
72/72 pairs, confirmed by literal subsets, and abstained on all 144
rows with the port disconnected. All 16 repeated-symbol clock rows
passed through length 1,024. The largest positive used 522,753 calls
and 1,023 distinct stored sums. In general the set can grow exponentially
with length until it reaches the size of the underlying group.

## Cost of using the observation

Each score sums future exclusions at three caps on the same 96 panels.
The [protocol](protocol.md) separates request caps 1, 4 and 12 from
work caps 64, 256 and 1,024. Every approved exclusion requires a
literal certificate. Full-pool checks count all completed requests.

| Policy | Request score | Work score | Full-pool checks |
| --- | ---: | ---: | ---: |
| Interleaved | 7,336 | 10,249 | 2,741 |
| Interleaved with sensor | 8,699 | 9,994 | 672 |
| Shortest first | 9,006 | 11,416 | 2,741 |
| Shortest first with sensor | 9,155 | 11,287 | 672 |

Against shortest-first the sensor won 43 panels and tied 53 at fixed
requests. It lost 37 and tied 59 at fixed work. Counting only verifier
requests hides the cost of measuring candidates.

[A separate experiment](reuse38.holo) on panels 400 through 431 allows
the checker to reuse immutable additions within a row. Ten verifier
traversals competed on archived rows. Reversing the row without rotating
it was the only one needing zero extra additions on all accepted rows.

| Shortest-first variant | Work score | Sensor additions | Checker additions |
| --- | ---: | ---: | ---: |
| Direct | 11,560 | 0 | 51,164 |
| Cached checker | 11,710 | 0 | 39,752 |
| Cached checker in learned order | 11,703 | 0 | 37,151 |
| Sensor and independent checker | 11,368 | 45,886 | 7,474 |
| Shared answers | 11,573 | 44,815 | 3,824 |
| Shared answers in learned order | 11,701 | 44,815 | 0 |

All 672 positive checks reused earlier answers or identity. The simplest
cached checker still won. Inspections and paid additions count, while
cache lookups, sorting, shared proposal generation and training time
are outside this cost model. These results do not establish a speedup.

## Can it recover the operation itself?

[The second search](rewire.py) was designed after the first transfer.
It gets the same archived bits and a single changed port. It can build
expressions from x, y, zero and at most two calls. A private shift u is
consistent within one row and varies between rows. The orientation is
fixed within each calibration. The fitter sees neither u nor the law.

On both shifted interfaces the third reply contradicted the inherited
instruction. Two of 66 expressions survived per interface. The selected
expressions were [sealed separately](adapters.holo) in `50cafc8dc`.
The unchanged port triggered no edit. A control port ignoring its
second argument eliminated every expression and the system abstained.

| Hidden interface | Learned expression | Errors before | Errors after |
| --- | --- | ---: | ---: |
| H(x,y) = x - y + u | H(x, H(0,y)) | 987 | 0 |
| H(x,y) = y - x + u | H(H(x,0), y) | 1,023 | 0 |

[The test](transfer38.holo) replayed the same 6,530 fresh rows on both
interfaces, using indices 500 through 531. With the wrong orientation,
404 and 458 clock rows failed. Binary shifts and graphs cannot separate
orientations because subtraction equals addition there. Both repairs
also passed 144 new product rows each and 78,057 operation-table cells
per orientation, including every offset at each tested modulus.

[Lean](Repair.lean) verified the two expressions rendered from the
saved bytes under the stated port equations, commutative monoid laws
and cancellation. The expressions cost two port calls per composition.
They remain separate from the Reader 38 weights. The search procedure,
intervention language, fixture design and proof arguments were supplied.
The result establishes a bounded ability to change an observation and
recover a prerequisite for it. Automatic invention of those languages
and a net cost advantage remain open.

## Replay

Run `python -B run.py check` in this directory using the Lab Python
environment, Lean 4.35 and the launcher's disk-backed Scratch. The
fitter runs in a separate process. The replay opens the saved weights,
rebuilds all eight packets, checks their bytes and reruns both proofs.

carrier: catalytic_tape
geometry: incompatible replies split an observation class under composition
tape-native loop: journal the parent, install and read the instruction, undo and compare bytes
repro: python -B run.py check
hardware dependency: none
