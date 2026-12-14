# Two changes to the reader's memory of a question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator

At [the previous checkpoint](../learning_to_build_questions/STOPPING.md)
a separate human-supplied search closed 17 banks by insisting on viable
branch sizes. This time the reader learned two ways to change how it
builds an observation. In the [sealed run](TRANSFER.md) they raised
complete banks from **25 to 43 to 44 of 64**. The first change also
recovered all 17 historical banks. These are separate populations.
No new physical channel was opened.

## What happened inside the loop

The reader starts with all possible rows. It scores a candidate
question according to how many pairs the answer will distinguish.
If d binary observations remain, either branch can accommodate at
most 2^(d-1) possibilities. The reader traces its first violations
and feeds those cuts back into its next search.

We supplied the diagnosis, the strategy of reconsidering a failed
subtree, a language of conditions and memory operations, the criterion
for preserving all previously resolved rows, the writer and validation
rule. The ten comparison operands include the response counts of a
partial pool, an incoming tap and their union, as well as the remaining
binary capacity. Four tap orders and four conditional operations
plus ordinary extension give 1,444 programs. The column order, which
two quantities to compare, what to keep and how far back to revisit
a failed choice are learned. The interpreter retains the last step
to support replacing it. It does not supply the diagnostic solver
or require equal halves when there is slack.

The [development receipt](development.holo) records the 96 fresh
tables by deterministic generator and digest, the failed branches,
candidate rankings, proposals, before/after examples and rejections.
At each revision the reader simulated all programs locally, then
replayed a shortlist of distinct effects and representatives of
each operation/order at three possible distances from failure.
It chose by complete banks, then unresolved rows, then search work.
A strict gain had to survive the next set of 64 validation banks.

1. The initial planner failed on 55 devices with 138 ambiguous rows.
   Its seventh instruction considered larger responses first. When
   a proposed union exceeded one child's remaining capacity it kept
   the current pool and skipped the tap. It could reconsider one
   parent decision. It left four devices and ten rows unresolved.
   On validation, 31 incomplete banks fell to three and 82 unresolved
   rows fell to six.
2. Before the next fit it reopened [reader seven](reader7.holo)
   and recovered its instructions from the weights. The next
   revision used the same inequality and order, starting a new
   pool at the incoming tap instead. It acts at the bad cut. This
   left one device and two rows unresolved. On a new validation set,
   two incomplete banks fell to one and six rows to two.
3. A third search could not improve the surviving case. It retained
   the failure and made no additional write. Reordering alone, using
   its own validated sequence, left 13 development banks unresolved.

The local model correctly anticipated whether a validation bank
improved in 30 of 31 and two of two cases, respectively. Its test
was whether at least one bad cut would become viable. One locally
repaired split still failed to resolve any additional row. Success
at an ancestor can also evade this local predictor. The second fit
had few residual examples. A more global explanation remains open.

The two edits used 896 and 1,024 Jacobian rows, confined to the
1,536 writable coefficients. A cold process [checked](retained.holo)
1,325 archived responses and 384 then 448 earlier writes, with
maximum drift below 1.12e-15, and reconstructed each parent on rollback.
[Reader eight](reader8.holo) is decoded without the training results.
The sealed selection and evaluation code is at `b8af34d7`.

## Where the edits transferred

[Independent replay](row_checker.py) checked each of 18,112 possible
rows. No planning allowance was exhausted. Counts below give complete
banks. Opposite orientations in the conjugation controls are genuinely
indistinguishable. Both controls stayed unresolved for every procedure.

| Bank | Count | Sixth | Seventh | Eighth | Order only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edges | 24 | 0 | 14 | 15 | 5 |
| Lattice placements | 8 | 5 | 8 | 8 | 7 |
| Signed frames | 6 | 2 | 3 | 3 | 2 |
| Conjugation controls | 2 | 0 | 0 | 0 | 0 |
| Small | 24 | 18 | 18 | 18 | 18 |

The eighth reader left 1,000 rows unresolved versus 1,666 initially.
That includes all 432 rows in the two negative controls. On small
banks, exhaustive checking found 21 feasible and three impossible.
Three feasible cases still defeated the new procedure. The eighth
instruction recovered 48 rows beyond the seventh, across four banks.
Only one of those banks became complete. It retained every row
resolved by its predecessor. Reapplying the fifth price edit lowered
the bill on two of the 44 complete banks for the chosen population.

The reader made **271 splits on 28 banks** that no singleton or prefix
in any of the four orders could reproduce on the same remaining rows,
even after swapping answers. Sixteen of the 19 newly complete banks
used such splits. This establishes an extension to the candidate
questions generated locally. It does not prove every successful tree
needs the new operation. The axes and OR actuator are still supplied.

| Control | Complete | Unresolved | Planning units |
| --- | ---: | ---: | ---: |
| Sixth | 25 | 1,666 | 3,494,113 |
| Seventh | 43 | 1,048 | 7,166,359 |
| Eighth | 44 | 1,000 | 7,344,897 |
| Eighth change alone | 35 | 1,404 | 5,804,760 |
| Reversed changes | 44 | 1,030 | 8,201,512 |
| Fitted orders only | 32 | 1,442 | 7,402,680 |
| Selected orders with memory tests removed | 28 | 1,576 | 4,590,986 |
| No parent reconsideration | 44 | 1,000 | 6,697,107 |
| Ascending keep | 30 | 1,466 | 4,644,730 |
| Two random edits | 29 | 1,388 | 4,949,932 |

The two changes cost more than twice the sixth reader's planning work
on this sample. The variant without parent reconsideration tied both
headline scores and saved 647,790 operations. Its tree differed on two
banks. The observed gain supports the memory changes. There was no
aggregate transfer advantage from reaching up to the parent. Fitting
the main program used another 3,325,666 counted local operations and
5,783,208 replay units, versus 8,924 and 1,330,457 for order only.
These are specific search counters, excluding training the writer,
validation and verification. See [all comparisons](transfer.holo).

In the 17 previously seen cases the old deployed procedure left 511
rows unresolved and its stand-alone sixth constructor left 60. The
seventh and eighth resolved all 1,888 rows. No test bank fed the fit.

## When the entire current menu is inadequate

On the remaining development case, a five-tap bank with 16 rows and
four readings, every successful first cut must split 8 and 8.
Single taps cover at most seven rows. Any pair covers at least nine.
[Lean](Reject.lean) verified the absence of the required cut over
all 32 masks and the exclusion of further OR extensions of an overfull
set. FormalGen locked the statements and rejected a changed column.
It checks the arithmetic and the supplied finite table. Python checks
that the executable programs act on those same data and preserve
previously resolved rows.

The next question is what the learner can build if it can operate
on the physical preparation before a read. This obstruction concerns
the four-read deadline. The five taps can separate all rows with
more readings. A claim about a relation absent even with unlimited
reads requires a separate alias control.

Run `python -B reproduce.py check` with the repository environment
and Lean 4.35. It runs fitting, the proof, cold retention and scoring
in separate processes. All receipts round-trip through nonzero borrowed
storage with validated restoration. The mechanism, data and claims
are finite software experiments.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the candidate and surviving sets, read, undo and verify SHA-256 restoration
repro: python -B reproduce.py check
hardware dependency: none
