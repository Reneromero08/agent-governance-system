# The cost of settling a tie

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search

**Reader 43 failed its inheritance test.** Four different procedures
issued exactly the same actions, edits, and bills throughout practice.
The cheaper choice on familiar data did not identify which ability to
carry forward. The deterministic tie-break kept a procedure that could
express just 60 of the next 144 targets. Another equally cheap procedure
could express them all.

## What the Compass actually built

On each balanced row, the reader pays to search from one end. It sees
where that search stopped and what it cost. It constructs a table of
directions for future jobs. Each table entry can be positive, negative
or unknown. Repeating the table with opposite signs on alternate passes
can represent a 106-step pattern using 53 slots. The compiler checks
at most 56 candidate lengths per search. It compares whole columns without
enumerating binary words of those lengths.

I supplied this language, the search trigger, the cost model and the
experimental tasks. The reader fitted the observation filter and the
procedure for searching, built its own tables from successive partial
records, filled missing cells and discarded tables on contradictions.
It could change what it deployed within that language. I identified
the tie and introduced the later self-test. No claim of autonomous
invention of the learning objective follows.

## First experiment

[Protocol](protocol.md) and [procedure](reader43.holo) frozen at
`6396f7fbc`. All comparisons used selected feedback. Training cost
1,788,284 solver units for both arms of 9,216 job presentations and
4,839,556 controller units over the 96 program evaluations. The
classification search made 1,461,096 label comparisons. These are
different resources. Reusing one set of rows in four orders does not
make four independent samples.

When both ends reported a failed join on the same row, the two votes
conflicted. A minimum-error classifier found the equality
`site == 3 and bill == 84`. Across the four practice orders it caught
all 812 contradictory pairs and also erased 1,580 nonconflicting
votes. Buying the classifier's lookup on every job made it less
attractive on practice. The reader chose no extra filter, eight
supporting pairs, a 96-job pause after search and positive repeats
only. The pause and support are measured in different units.

[New clocks](clocks43.holo) were built after reload. A second restart
used [128 new jobs per stream](transfer43.holo) to count complete
tables that predicted the entire hidden continuation and cost less
than switching on a failed join. There were 48 independent bags, each
run under three primary orders and four other orders. Each prefix
comprised 640 jobs. Here and below smaller bills are better.

| Procedure | Prefix bill | Complete tables | Verified follow-ups / 144 | Installed on fair noise / 48 |
| --- | ---: | ---: | ---: | ---: |
| Reader 43 | 8,057,368 | 21 | 21 | 3 |
| Reset procedure on the same tools | 7,398,669 | 104 | 51 | 48 |
| Simple fixed procedure | 7,119,244 | 52 | 51 | 48 |
| Force the filter | 7,926,839 | 30 | 30 | 5 |
| Force the filter and allow both signs | 6,830,072 | 75 | 75 | 13 |

The learned rule produced 30 fewer discoveries than reset, with a paired
95% bootstrap interval of 18 to 42 fewer. It spent 9,834,560 on prefixes
and follow-ups against 9,014,973 for reset. Even the best diagnostic
arm wrote on too many noise streams to meet the competitive threshold.
It remains a diagnostic control.

The prefix price was 14.80% below Reader 41 and 10.18% below Neon's
Wave 31A under that controller's strict tariff. The latter comparison
favored Reader 43 on only 23 of 48 bags. Quadrupling the charge per
packed comparison raised its bill to 8,205,265. These aggregate
work units measure the specified tariff. The original historical
comparison also replayed exactly. On the old 98,304 primary jobs
Wave 31A spent 6,790,584 versus 6,808,698 for perfect hindsight choice
among 13 older rules per stream. It did not beat that hindsight control
on the full six-order historical suite.

## Where the choice mattered

[Retrospective audit](ties43.py). The four minimizers paid 687,029
each, with identical practice histories. Two adaptive yes/no questions
about their last actions on synthetic 98-trit histories separated all
four. Two is optimal for four possibilities with binary answers.
This identifies a procedure. It cannot tell a learner which one will
be useful.

| Required pairs | Can reverse signs | Representable continuations | Verified |
| ---: | --- | ---: | ---: |
| 8 | No | 60 | 21 |
| 12 | No | 60 | 21 |
| 16 | No | 60 | 21 |
| 16 | Yes | 144 | 51 |

The representability audit uses the future in the grader alone. For
each possible length it checks the signed relation at every pair of
positions that far apart. A single violation rules out that length.
Missing observations and inference cost can still prevent a solution
when a valid length exists.

There is a second limitation. In the original unreflected rows of 23
bags, an occasional pair of stopping sites (3,2) pointed toward the
opposite end even with both votes agreeing. On those 69 streams,
Reader 43, reset and the forced two-sign filter all scored zero.
On the eight bags containing double joins without such a reversal,
the last control recovered 24 of 24. This is a retrospective association
with the row generator. It is not a signal exposed to the reader.

## Follow-up on independent bags

[Follow-up design](followup.md) and [fifth view](revision43b.holo)
frozen at `e3eaf974e`. After seeing the first result, I added a
[challenge](challenge43.py) that samples short blocks from the
original paid practice records, repeats them, then tries reflecting
every other block. Mirroring the action and stopping site reproduced
all 2,304 physical practice row pairs. Seventeen of 48 generated
streams separated the tied programs. The procedure allowing sign
reversal with 16 supporting pairs won by 80,033 simulated units. No
fresh solver outcome went into that decision.

On 48 new bags, the [revised reader](clocks43b.holo) used this
instruction to build its next clocks. The [cold test](transfer43b.holo)
counts every failure in the denominator, including missing tables.
All rows in this table use the same new jobs. The two experiments
should not be compared by subtracting scores across different bags.

| Procedure | Ordinary / 48 | Reversing / 48 | Switched / 48 | Verified / 144 | Installed on noise / 48 | Combined bill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Reader 43 | 21 | 1 | 3 | 25 | 3 | 10,355,361 |
| Revised Reader 43b | 21 | 21 | 21 | 63 | 0 | 8,984,597 |
| Enable sign reversal alone | 21 | 21 | 21 | 63 | 5 | 8,889,930 |
| Reset | 21 | 21 | 21 | 63 | 48 | 9,005,099 |
| Simple fixed procedure | 21 | 22 | 21 | 64 | 47 | 8,759,806 |
| Force filter and enable reversal | 31 | 31 | 31 | 93 | 9 | 8,261,948 |

**The repair passed.** The gain over the original was 38 verified
discoveries with a 95% paired bootstrap interval of 26 to 52. The
revised reader spent 13.24% less, including 100,388 controller units
for comparing the alternatives on reused records. That charge covers
compiler work, excluding the common training history, materialization,
proof checks and weight I/O. The prefix alone saved 14.06% on the
original. The learned procedure installed 109 clocks and discarded
46 across the primary streams. All 63 retained clocks predicted the
full 128-job continuation and beat join. The other 81 attempts
count as failures.

**The stronger claim failed.** One sign-permission bit recovered the
same 63 successes for 94,667 less work. The stricter support rule
reduced observed noise installations from five to zero. Five of 48
is just above the 10% engineering ceiling. No population claim about
zero false alarms follows. Reset had the same number of discoveries
but also exported 41 complete patterns that failed the exact test.
Forcing both mechanisms reached 93 with nine noise installations.
That control exceeded the registered noise ceiling.

The next experiment should give the reader two independently acquired
measurements of the same hidden orientation and charge for obtaining
the second. Keep the complementary failure cases where agreement
is misleading. Test whether the learner can identify those failures,
choose a discriminating measurement and recover the extra coverage
without increasing false installations. Keep the reset, one-bit and
forced controls. A stronger competing procedure should have the
same access and budget.

## Verification and limits

The independent [chronological verifier](witness43.py) rebuilds a
table from the paid sign history alone. It checks actions, edits,
charges and the export against the packed implementation. Both agreed
on all 13,122 eight-trit tests and the evaluated traces. Re-executing
the learned actions checked answers and bills on the underlying row
searches. Replaying with the other arm absent checked feedback access.
The prefixes in each study cover 215,040 jobs including stress orders.
The assessment uses a further 43,008 jobs per study. Each group of
seven orders reuses its base rows. The independent unit is the bag.

[Clock.lean](Clock.lean) has four statements locked by
[FormalGen](proof43.py). Lean 4.35.0 verified repair from a faithful
partial pair, prediction conditional on a continuing relation,
uniqueness of its sign for a known nonzero pair and failure to infer a
sign from two blanks. A mutated conclusion failed the lock. These
statements cannot certify that an observation is faithful or that
a pattern will persist.

The original writer solved two rank-256 systems. Its descendant
solved two rank-320 systems and preserved the old fourth view.
Both stages edited only the 1,024 permitted attention entries and
reconstructed their parents byte for byte. EIGEN_BUDDY held the
search instructions. The generated per-stream tables crossed the next
restart in ordinary typed .holo records. The network did not generate
the compiler or the challenges. Each packet went through the Lab
schema and a dirty-byte loan with matching SHA-256 before and after.

Three parallel OpenCode Go explorers and three implementation
responses were verified as `opencode-go/deepseek-v4.1-flash`.
A redundant full-class request was stopped after the smaller implementation
had passed. I verified the successful companion's route and text
independently in OpenCode's session store. Flash supplied the
[paired filter](clean43.py), the packed match operation in
[the clock](phase43.py) and the [reflection](challenge43.py).
I designed the experiments and software interfaces, implemented the
online state machine, integrated and graded the work, and checked
the reports. One explorer read a cost comparison backwards. The
historical replay determined the sign.

## Reproduction

Use the Lab Python environment with the project dependencies, managed
disk Scratch and Lean 4.35.0. The original numerical environment used
one thread each for OpenBLAS, MKL and OpenMP. No model API is needed.
Each check reuses the three process boundaries. The .sha256 files
pin the six packets separately.

```sh
python -B -m unittest -q test43
python -B run43.py check
python -B ties43.py
python -B run43b.py check
```

carrier: catalytic_tape
geometry: partial signed words, their contradictions and candidate clocks
tape-native loop: borrow, transfer, undo, verify SHA-256 and restore parent weights
repro: python -B run43.py check
hardware dependency: none
