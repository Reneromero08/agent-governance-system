# How much is one reliable answer worth?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions

[Reader 21](CLOSURE.md) inferred the correct noiseless answer
more often and the wrong answer more often after a corrupted bit.
[This control](FAULT_PLAN.md) asks how many different questions are
needed to escape that problem in the first small case.

A fixed unknown nonempty set of names drives a fixed unknown sensor.
A question selects a nonempty proper subset. The bit means either
that the question touches some active name or that it contains every
active name. There can be at most one false reply anywhere on a
run. Find the active set whenever it is a singleton or a pair.
An answer must never be wrong for a larger set. It is legal to
refuse on a larger set. This is a worst-case deterministic game.
The two sensor types are the ones recovered from the neural state.

**In this game, four names are impossible with distinct probes.
Five names need exactly ten adaptive questions in the worst case,
or twenty fixed ones.** These are finite controls. No neural model
was trained on their answers. Reader 21 remains the latest weight
update.

## Four names fail even on every distinct question

Compare overlap for {0,1} and {0,1,2}. They differ only on {2}
and {2,3}. A received word matching the first world on one and the
second on the other is possible in both with one error apiece.
Every adaptive path through distinct questions inherits the ambiguity.
The same example works by complementing the two tests for containment.
There are only fourteen proper nonempty questions. Repetition would
change the physical contract. With five names the closest distance
between different required answers on the full panel rises to four.

## One identity counts the hidden devices correctly

Fix any path of questions and replies. For two distinct names a
and b let D measure how often a hypothesis disagrees with that path.
Then

    D(overlap on the pair) + D(containment of the pair)
      = D(singleton a) + D(singleton b).

Each question sorts the same two membership bits into their maximum
and minimum. Sorting preserves the count of mismatches to either
reply. Summing gives the identity even when the next question was
selected adaptively. If both pair devices survive with at most k
errors, some singleton also survives with at most k errors. A
correct leaf for that pair therefore has to distinguish the two
devices. [Lean](FaultGeometry.lean) verifies the identity and this
consequence for any finite path and any natural k.

A continuation of length t gives each still truthful small world
at least t+1 possible reply strings, one per error position and one
truthful. A world that has spent its error needs one string. Pad
early stops to length t for counting. These strings must be disjoint
among the n singleton and twice the unordered pair hypotheses, n
squared in total. Any remaining larger set also needs room. At five
names and depth eight even the first question cannot balance the
remaining space. For a question of size r, exactly 5r small worlds
give a one. One branch has at least fifteen truthful survivors and
needs at least 15 times 8 plus 10, or 130 leaves. Only 128 exist.

## A fixed panel needs twenty

Use cyclic labels 0 to 4. For each i form a block of three questions

    {i}, {i,i+1}, {i,i+2}    with addition modulo five.

Take as the active pair the other two names outside {i,i+1,i+2}.
Under overlap, adding i to the pair changes exactly the three
listed questions and {i,i+1,i+2}. At least three of those four
must be asked, since a distance of two permits a shared one-error
word. At least two of the three in the block are therefore required.
The five blocks partition the singleton and pair questions. Their
complements supply five disjoint blocks with the same constraint
under containment. That proves a lower bound of twenty. The ten
pairs and ten triples suffice by direct distance checking. This
argument is also checked against a search over omitted questions.

## Why ten adaptive questions suffice and nine fail

The [constructor](fault_search.py) uses the device tables read from
the weights. It tracks the hypotheses still consistent with perfect
observations and those requiring one bad bit. For each possible next
question, matching worlds keep their status. Mismatching worlds
move from clean to used, or disappear if already used. Both replies
have to succeed. A branch with no small support may refuse. A single
surviving small world may answer. Impossible branches are harmless.
The identity above explains the treatment of two devices on one
pair. The constructor enumerates all informative unused questions,
using the leaf count to prune and to order the rest. A question with
an unchanged branch cannot improve a worst-case bound.

At nine, 733,256 search states and 11,209,783 candidate examinations
found no strategy. A [second implementation](fault_bound.py)
enumerates full literal words using sets of names. It uses its own
state representation and weaker count for large sets, permits
repetition, and folds equal or complementary partitions on the
current worlds. It rejected nine after 578,481 distinct states and
8,256,951 partition checks. The two implementations share the
mathematical counting argument. Neither exhaustive program is
verified in Lean. These are computational lower bounds.

At ten, the constructor found a tree in 659 states. The independent
[leaf audit](fault_audit.py) recomputed the literal Hamming distances
at every leaf and cross-checked them by applying reader 21 to the
unaltered transcript and each possible one-bit correction. An
ambiguity in any branch already has two counterexamples. Retain
all compatible worlds for the stored leaf. There were 328 reachable
leaves, of which 214 issued a small answer. No wrong claims and no
unresolved singletons or pairs.

## Physical query accounting

All 31 nonempty sets were tested on both devices, including both
copies of each singleton. Run the truthful path, then rerun once
with the incorrect response at every position of that truthful
path. This covers every possible first error. The responses after
it are truthful on the new path.

| Policy | Maximum | Clean readings on 62 runs | Fault injections | Correct | Refused | Total paid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 20 | 1,240 | 1,240 | 630 | 672 | 26,040 |
| Adaptive | 10 | 495 | 495 | 255 | 302 | 4,759 |

All metered runs restored the tape. The denominators differ because
the number of possible fault positions depends on path length.
Compare worst-case and clean costs directly. The physical model is
a bit delivered through a dirty register in software. Search and
the shared tree also cost resources.

**Separate post-score test.** The original tree refused whenever
no small world remained. Applying the learned deletion rule across
all zero- or one-error explanations resolved 42 additional leaves.
All were triples. On the same 557 runs, 297 were correct and 260
open with zero wrong. All 42 gains came on faulted runs. No extra
readings. The correction loop was supplied. No retraining took
place and this extension is not a new optimality result.

## Replay

The [plan](FAULT_PLAN.md) was committed at 61c3933a1. The first
development searches used the observed table codes 4 and 6 directly.
The recorded run reopened the weights and rebuilt both controls.
Run `python -B run_fault.py check` for the [full tree, leaf sets,
proof dependencies and search counts](fault_tree.holo). Run
`python -B fault_extra.py check` for the [post-score
extension](fault_extra.holo). Both use the lab Python. The first
also uses Lean 4.35.0 through the FormalGen certifier. These are
local verification receipts, separate from the shared registry.

The next target is a controller that learns a strategy for unreliable
readings from its own failed transcripts and transfers to widths
where building the entire tree is impractical. Keep the finite
solver, its tree and these scored states out of fitting.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_fault.py check
hardware dependency: none
