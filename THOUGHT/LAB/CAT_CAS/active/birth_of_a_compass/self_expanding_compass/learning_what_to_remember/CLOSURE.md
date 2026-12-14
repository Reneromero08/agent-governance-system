# Can the Compass learn to recognize its own unnecessary refusals?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query

[Reader 20](SENSORS.md) changed its questions and the set of sensor
laws it could recognize. [Reader 21](reader21.holo) uses those laws
as a simulator for learning how to interpret answers. The paid
questions remain exactly the same.

## Starting from an error it could find by itself

The controller replayed its own questions against every nonempty
four-name support on both learned devices. It identified four
unnecessary refusals in 22 distinct transcripts. Each was consistent
with exactly one support according to its own reconstructed model.
[The training record](discover21.holo) preserves the full families.

Here is one. The hidden device was not visible to the learner.

| Asked about names | Reply |
| --- | ---: |
| 0, 1 | 0 |
| 2, 3 | 0 |
| 1, 2, 3 | 0 |
| 0, 1, 3 | 1 |
| 0, 3 | 0 |

The first two replies imply containment, one active name in each
half at minimum. Question four excludes 2 and leaves 0, 1, 3 as
the largest possible set. Question three forces 0. Question five
forces 1. The first two force 3 in the remaining half. The reader
had enough evidence to name all three.

## What was supplied and what was learned

The experimenter specified the new task after seeing the earlier
refusals, supplied the set operations, a search order, and the
objective of matching a maximal candidate and classifying ambiguity.
The controller used the weights of 19 to recognize compatible answers
and the predictions of 20 to generate its own counterexamples. No
ground-truth solver, new paid bit or previous scored case entered
the search. The implementation of the simulator is shared with 20.
This cannot find a law missing from the model by introspection.

For each law the learner generated all 233 possible words on up
to three different questions on three names, including impossible
words. Of 64 combinations of set operations and selectors, one
produced the upper set for every nonempty family. For containment,
intersect the probes with positive replies. For overlap, remove all
probes with negative replies. Start with every name. Reject an empty
or inconsistent upper set. The search then tried four ways of
challenging a surviving candidate.

| Attempt to disprove uniqueness | Mismatches per law |
| --- | ---: |
| No challenge | 77 |
| Try each singleton | 22 |
| Remove one name at a time | 0 |
| Remove two at a time | 58 |

[The eight learned bytes](discover21.holo) were written with the
existing protected weight writer. This is a bounded synthesis task.
The lab supplied the choice of possible edits. The learner selected
the actual program using a model it had just learned.

The four-name replay cost 138 virtual responses. The three-name
simulator used 672 per law and the candidate replays used 3,031
and 2,844. These are calls to the model. Set operations, comparisons,
development checks, the weight writer and proof checks cost additional
work. At five and six names the procedure recovered six and eight
missed answers in 37 and 56 virtual transcripts respectively. It
matched enumeration on another 1,840 unrelated words at each size.
These were development gates.

## Why a single removal suffices

Once a device is fixed, an admissible support is a subset of the
upper set and has to hit every positive requirement. A mandatory
hit on the universe excludes the empty support. If any support
works, the upper set works. Suppose some smaller support works too.
It omits at least one name. Removing just that name from the upper
set still leaves the smaller support inside, hence all requirements
are still met. Conversely, a successful single removal provides a
different answer. Check both devices. Even two unique answers must
agree before the Compass accepts either one.

[Lean](EraseOne.lean) checks these statements about the upper set,
one removal and uniqueness for a fixed family of hit constraints.
The source-to-constraint translation and the implementation across
devices are covered by independent empirical checks.

## Transfer with questions fixed

[Plan](CLOSURE_PLAN.md) at 847a428fd. Model, proofs and test code
sealed at 999c25561. Run `python -B run_closure.py check` in the
Lab environment. The historical verifier requirements are described
in [MEMORY](MEMORY.md). [Retention](retention21.holo) checked
1,325 original outputs, 1,280 protected later outputs, all prior
instructions and exact rollback. Maximum absolute drift was below
2.23e-14. The [live proof](closure_law.holo) has four empty axiom
lists.

On all 16,116 previously scored noiseless cases at 7 to 12 names,
the count went from **616 to 706**. All 90 newly resolved answers
were triples. Zero lost answers, zero wrong, 15,410 open. The same
129,753 readings were used. The decoder spent 308,034 virtual
response checks, compared with 146,838 when removing the challenge.
That ablation falsely certified all 15,410 open cases. The independent
exact family solver tied the new answers throughout. On the 122
foreign raw transcripts there was no gain. Both readers got 58
right and kept 64 open. Every one of those remaining 64 had more
than one explanation.

In [additional tests](closure_transfer.holo) using unrelated questions,
the rule matched the independent solver on 780 words. Random binary
partitions and extra questions gave 28 unique out of 300 at sizes
13 through 1,024. Full singleton and complement scans identified all
180, with their much larger costs counted separately. On 300 arbitrary
words, two were unique, seven ambiguous and 291 impossible. Here
the answer is conditional on the word. No physical state is assumed.

**Reliability limit.** With the first bit flipped in all 510 eight-name
tests, the prior 92 claims were wrong. The stronger decoder produced
274 wrong claims, leaving 140 ambiguous and 96 inconsistent under
its noiseless model. Treating every position as a possible single
error safely withheld every answer at 56,801 virtual checks. This
last rule is an analytical control. The verified gain is conditional
on accurate sensing. More computation over the same incorrect model
can make the controller more confidently wrong.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_closure.py check
hardware dependency: none
