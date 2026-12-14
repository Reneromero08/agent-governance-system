# A question from each side of a region

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors

On **61 of 480** fresh switch banks, the [lower bound](STAR.md)
ruled out four follow-up questions. On those same 61, a learned
rule generated questions directly and guaranteed every surviving
one- or two-switch target within five readings. The previous selector
also guaranteed all 61. It made 698 calls to preview future decisions.
The new rule needed none. It gave up one actual three-switch answer.

## What the Compass learned

If the leading explanation is AB, there are just four ways for a
question to touch it. Include A, B, both or neither. The proof used
those four regions to show why some rivals must be handled separately.
Here the same regions suggest **where to ask**. The remaining switches
determine which question in each region to try.

[Practice](discover33.holo) simulated 9,245 noiseless pair openings on
six to eight switches with two errors still allowed for alternatives.
The supplied screen selected 48. The learner compared all 72 supplied
programs using worst-case success, solved path mass and work. It chose
`[0,3,2]`, tied with `[0,5,2]` under that score.

1. Use the first small target with the most errors left as the anchor.
2. Count how many surviving explanations mention each remaining
   switch. Give the least frequent ones the least significant bits.
3. In each region, construct the first and last legal question in
   that order. Follow prefixes of the excluded questions. Skip a
   branch if the number excluded fills its entire capacity.
4. Score at most eight proposals with the inherited scorer. After
   each answer, rebuild from the remaining explanations. Once no
   small target survives, use the inherited disagreement sampler.

The [generator](region_questions.py) avoids enumerating complete
question masks at these decisions. The opening, survivor construction,
finite program search during practice and exhaustive grading still
cost work. I supplied the projection language, proof-based screen,
fitting criterion, verifier and weight-writing repair. The experiment
shows selection and reuse within that language.

## Frozen comparison

[Plan](REGION_PLAN.md) and [transfer conditions](REGION_TRIAL.md)
were committed with the trained [reader](reader33.holo) at `fd9ad8c12`.
The [earlier 57](past33.holo) were visible before design. The direct
rule retained all 57 guarantees, the narrow beam 56 and the unsorted
control 35. Only the [fresh panel](score33.holo) below tests transfer.

The 480 two-law devices with eight to twelve switches cost 5,260
opening readings, including 693 for the 61 flagged cases. The other
419 are recorded and excluded from this comparison. Each method gets
the same prefix and at most five more distinct legal questions per
case. A guarantee means identification on every legal reply path for
each surviving singleton and pair. A larger target can remain ambiguous.
An actual answer requires a single surviving set of any size.

| Method | Guarantees / 61 | Actual answers / 61 | Paid follow-ups | Preview calls | Live partial scores | Live complete scores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct learned rule | 61 | 59 | 197 | 0 | 0 | 1,528 |
| Previous selector | 61 | 60 | 197 | 698 | 8,236 | 990 |
| Narrow beam | 60 | 60 | 197 | 0 | 8,398 | 983 |
| Fixed first pair | 1 | 18 | 275 | 0 | 0 | 2,196 |
| Random, same menu size at its own states | 6 | 44 | 250 | 0 | 0 | 1,964 |
| High credit, natural bit order | 31 | 59 | 201 | 0 | 0 | 1,564 |
| Inspect direct first, then fall back if needed | 61 | 59 | 197 | 691 | 0 | 1,528 |

All claims were correct and the paid record restored. Both main
methods refused seed 109551063. On 109551075 the previous selector
identified mask 56, a triple, while the direct rule refused. The
guard never needed the fallback. Previous previews also scored 30,390
partial and 3,264 complete candidates. The direct rule scores more
complete candidates on the live path and pays for ordering and prefix
checks. These counts do not measure elapsed time. The direct rule
met the specified guarantee test on the selected families. Keep the
previous reader available for other families and larger targets.

## What survived a change of names

The [island experiment](ISLAND_ORDER.md) motivated a post-score
test. [Seven permutations](order33.holo) per family preserved all
427 guarantees for both methods. In 69 of the 427 presentations,
the first direct question differed after undoing the permutation.
These are repeated presentations of the same 61 cases. The outcome
was robust here even though the choice of question depended on names.

## Where five fails

Practice cases 13 and 43 both passed the screen for a lower bound
of five. Both controllers missed both at five. An exact minimax
grader found that four and five were impossible and six sufficient.
The [adversarial certificates](limit33.holo) cover every legal next
question, recursively choosing a reply that defeats the remaining
budget. The two trees contain 14,234 and 22,802 nodes. A separate
walk recomputes each reply and checks the capacity loss at each leaf.
Both unchanged controllers found their own six-reading solutions
without access to the grader. These are retrospective practice checks.

A lower bound of five can be loose. The next test should require the
learner to distinguish an insufficient budget from a weak proposal
rule before spending on a wider search. Keep these cases as regression
checks and use fresh examples for fitting and transfer.

## Verification and replay

The original 704 response constraints had rank 696. I kept all
640 protected responses and the 24 addresses the new decoder uses.
The resulting system had rank 664 on the same 896 writable weights.
The [cold check](rule33.holo) retained 1,408 responses exactly,
limited drift on the 640 to about 1.33e-15, rejected 24 mutations
and rolled back exactly. A [separate check](first33.holo) covered
1,325 earlier responses. The preflight receipts preserve the first
verifier spelling before replacing a literal Unicode sign with its
ASCII escape in Python.

FormalGen locked the [Lean statements](RegionRank.lean) for finding
an available leaf with spare capacity and bounding the menu size.
The checker also compared 1,600 endpoints to literal enumerations.
The transfer and adaptive guarantees are computational checks.
The Lean statements cover only the two abstract properties.

Run the main check and the two separate post-score checks here.

```sh
python -B run_regions.py check
python -B region_stress.py check
python -B region_limit.py check
```

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_regions.py check
hardware dependency: none
