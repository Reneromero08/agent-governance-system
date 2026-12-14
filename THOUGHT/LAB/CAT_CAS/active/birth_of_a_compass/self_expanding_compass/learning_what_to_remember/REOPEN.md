# The reader learned to challenge a premature answer

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels

Reader fourteen could say it had identified the last switch while
another switch could still matter. **Reader fifteen found the
missing question in its own simulations.** On 54 fresh devices
at the original budget it certified 18 answers and left 36 open.
Its parent had given 36 wrong answers. All 18 revised answers were
forced by what the reader had measured.

The new reader did not solve any larger linked class in the primary
54-device test at that price. With more replies available it could
resume and identify more switches. A simple check followed by refusal
tied at the original cap and spent less. The [plan](STOP_PLAN.md)
was frozen at `7aa64594e` before the new panels were run.

## How the learner found it

The previous [post-score check](BUNDLES.md) was supplied by the
researcher. This experiment asked whether the controller would
recover it using its stored observation model. No prior test banks
or answers were supplied. We widened the simulated possible sets
beyond two and allowed the learner to see three features per
switch. We supplied the search and the four recovery procedures.

Across 243 nonempty sets at widths three to seven, the learner
found 80 terminal records. In 35 records the same sequence of
answers was compatible with more than one true set. The smallest
case is a three-switch device. After separate positive readings
for 0 and 1 the planner had eliminated every alternative in its
two-switch model. Adding 2 still left the entire record unchanged.

The learner compared 512 pairs of a selection rule and a
confirmation bit. Sixteen separated every correct stop from every
incorrect stop in these simulations. Minimizing further queries
and selected wires yielded this test.

1. Leave out names in the proposed answer.
2. Leave out names already excluded by a negative reading.
3. Ask about the rest together. If nothing remains, or the answer
   is negative, close. Otherwise investigate the remaining names.

At widths eight and nine, the learner simulated all 766 nonempty
sets. Suspending judgment left 685 unresolved. Adding all tested
names returned 636 incorrect answers. Restarting the old procedure
on the residual left eight unresolved. Individual checks finished
all 766 using 8,207 answers. This was the selected procedure.
It subsequently recovered 96/96 held-back simulated supports versus
32 for the parent. The [write](omission.holo) added three bytes
`[17,0,2]` to the [inherited network](reader15.holo).

## Physical simulator transfer

The [sealed traces](resumed.holo) preserve the queries, including
those left unfinished at smaller allowances. Each negative answer
eliminates all selected names. Each positive one requires at least
one member. The [separate evaluator](reopen_score.py) reconstructed
those constraints without a two-switch limit. It also tested the
actual fixture records and intervened after removing the links.
A certificate requires that the evidence leaves exactly one set.

| Procedure | Original | Medium | Wide | Paid at original | Paid at medium | Paid at wide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reader fourteen | 10 | 10 | 10 | 575 | 575 | 575 |
| Check and suspend | 18 | 18 | 18 | 619 | 619 | 619 |
| Reader fifteen | 18 | 33 | 54 | 658 | 1,491 | 2,632 |
| Check and restart | 18 | 45 | 53 | 658 | 1,263 | 1,412 |
| Individual scan | 0 | 24 | 54 | 678 | 1,920 | 4,416 |
| Hand binary splitting | 13 | 44 | 54 | 638 | 1,284 | 1,405 |

Entries in the three budget columns are certified cases out of 54.
The respective allowances per device are 2 log2(n) + 1, 6 log2(n) + 4
and 2n. Reader fourteen had eight additional correct guesses that
depended on the support limit. Only that reader reported any
unsupported answers. The [scores](resumed_score.holo) include selected
field counts. For example, binary splitting at the wide allowance
used 4,803,833 selected fields versus 5,932,873 for the learned rule.
The selected continuation generalized poorly to sparse, wide banks
at the medium cap. Small, uniformly enumerated simulations put
more weight on dense sets. This is a possible explanation to test.

## Counting every possible set after scoring

A [decision-tree audit](stop_partition.py) visits both replies to
every pre-confirmation question. At each leaf, every proposed name
is forced by at least one surviving positive clause or the known
nonempty condition. Every positive clause is already satisfied by
the forced names. Every name outside the remaining upper set was
excluded by a negative answer. This leaves an exact interval of
possible sets. Any subset of the optional names can be added.

The discovered question covers precisely those optional names.
When there are b of them the interval has 2^b members. For a
nonempty optional group, the empty addition needs one more bit.
Every nonempty addition needs that bit and b singleton answers,
with the first answer reused when b is one. Counting these disjoint
intervals by cardinality accounts for all 2^n − 1 possibilities.
A literal replay up through width ten checked the cost histograms.

| Width | Original bits | All singles and pairs | Triples certified | All triples | Worst bits for any nonempty set |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 9 | 136 | 14 | 560 | 22 |
| 32 | 11 | 528 | 32 | 4,960 | 40 |
| 64 | 13 | 2,080 | 66 | 41,664 | 74 |
| 128 | 15 | 8,256 | 132 | 341,376 | 140 |
| 256 | 17 | 32,896 | 268 | 2,763,520 | 270 |

At width 256 the rule also certifies seven quadruples at 17 bits.
It covers all nonempty sets within 270 bits. These are exact
[finite counts](stop_partition.holo) under the noiseless overlap
law. This does not require testing 2^256 separate physical devices.
A binary decision tree of depth 17 has at most 131,072 leaves.
If 32,896 distinct singleton and pair answers must remain exact,
at most 98,176 leaves remain for everything else. No strategy can
guarantee every triple at this price. Whether the reader can
reallocate its questions to do better than 268 without sacrificing
one of the 32,896 is the next test.

## Verification and limits

The [cold audit](retention15.holo) preserved 1,325 archived values
and 896 earlier written values with maximum drift below 2.6e-15.
The rollback restored the previous weights. FormalGen checked the
statement lock. [Lean](Closure.lean) verified acceptance, reopening
and individual recovery conditional on a sound proposed subset,
coverage and the overlap law. The finite counts and experimental
results were checked in Python. Run `python -B run_reopen.py check`
and `python -B stop_partition.py check` with the Lab Python and
Lean 4.35. These panels use the same calibration design as reader
fourteen. This is a learned repair in a supplied language. Detecting
the need to extend the simulator itself remains open.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the paid evidence and alternative supports, read, undo and verify SHA-256 restoration
repro: python -B run_reopen.py check
hardware dependency: none
