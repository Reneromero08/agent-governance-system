# A long history can hide one repeated question

FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_spool.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window

Research-Gate: diagnostic blind reconstruction and failed competitive test for compass-counterfactual/054

[Protocol](SPOOL_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/054.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/054.result.json) · [Seal](spool.holo) · [Ledger](spool_ledger.json) · [Prices](spool_pairs.json)

**STOP_LOCAL_TUNING.** The Compass reconstructed 32 of 32 anonymous streams up to rotation. Ten met the prospective three-level condition. All six alternatives also reconstructed all streams. The entropy rule used fewer measurements on both panels. It also asked an informationally equivalent first question at 443 of 452 measured widths across the streams. No two consecutive links survived exclusion of questions reproducible from a control's first answer.

## What the Compass received

[Unison](unison.md) had complete public calibration. Here the learner started with only a length of 64 and two symbols. The experimenter extracted one circular incidence stream per archived file. The source panel marks whitespace. The board panel marks lowercase ASCII. A private device counts how many windows match any word in a submitted set. Positions and identities remain hidden. Repetition within a file matters. The target is the circular bit string, with no claim about rebuilding the source file.

We supplied cyclic conservation, the Euler feasibility procedure, a compiler for jointly counting several possible continuations, a two-step objective, candidate generation and the requirement to finish one window size before moving on. From the measured counts the controller constructed possible continuations and actual rival cycles, searched for predicates to separate them, and used answers to generate its next tests. The procedure runs until its stopping certificate. No calibration streams, prepared stages, human corrections during the run or learned weight changes.

If two rival cycles share every shorter count, their difference at the new width is an integer vector D. A predicate selects some coordinates. Exactly the predicates whose selected D entries have nonzero sum can distinguish these two histories. Keeping all earlier evidence and withholding that whole class makes any adaptive procedure blind to the pair at this width. The first live question at every paid width separated a pair constructed before the answer. There was always a different single-word test separating that particular pair. A single word need not recover the whole live answer.

## Registered outcome

| 16 streams per panel | Source | Board |
|---|---:|---:|
| Live count releases | 301 | 301 |
| Single continuation | 432 | 503 |
| Arithmetic packing | 340 | 363 |
| Random split | 361 | 367 |
| Collision | 301 | 299 |
| Entropy | 300 | 299 |
| Static compound code | 302 | 300 |
| Files reaching three levels | 7 | 3 |
| Longest chain | 17 | 3 |

A link requires an alternative answer at the previous width under which the next predicate becomes constant on **every** possible continuation. On the observed branch it must separate two compatible cycles. The check retains every observation through the preceding completed width when assessing new ambiguity. The counterfactual changes the parent answer while preserving all widths before that parent. It witnesses relevance depending on the outcome. It does not establish that the chosen parent was the only way to acquire that outcome.

The gate required eight releases saved on each panel. Live spent one and two extra respectively. The live masks contained 683 and 1,026 words in total. Entropy used 683 and 1,018. The respective largest paid widths were 27 and 16 bits. Free inference continued up to widths 47 and 32. Raw disclosure would be 1,024 indexed bits per panel, a different interface. Each count release is an integer in 0 through 64, so the number of releases is not a bit saving.

Live considered 201,891 and 498,642 nonconstant candidate scores counting repeated lookahead work before memoization. Entropy used 9,991 and 21,393. All methods did 5,366 and 8,428 connectivity checks respectively. Observed live CPU was 0.431 and 0.806 seconds versus 0.138 and 0.198 for entropy. Source extraction, all arms and sealing used 3.343 CPU seconds and 4.256 elapsed. Grading including rotation and cold replay used 4.617 CPU seconds. Total wall 8.875 seconds, process peak 600,580 KiB. Separate replay and post hoc proofs excluded. Exact census only.

The [independent verifier](verify_spool.py) checked the rotations, counts and rival contrasts against actual words. The [driver](audit_spool.py) reproduced every strategy from only its recorded releases with cleared search caches. Moving the starting point by 17 left all live decisions and output unchanged. Check mode reproduced the packet, ledger and paired scores byte for byte.

## Why 17 levels need not mean 17 inventions

Post hoc. In the third source stream the longest chain asked how often an all-zero word occurred, for lengths **9 through 25**. Each answer matters to the next question. The entire sequence can be specified by one loop.

In fact this metric permits arbitrary depth. Take two marks on a circle with m blank positions in each gap. At width k + 2, for 0 ≤ k < m, compare with gaps k and 2m − k. At every earlier width each window contains at most one mark. Every possible single-mark word occurs twice, leaving identical all-blank counts. At the new width the unequal gaps yield one extra all-blank window. The alternate count plus the earlier evidence fixes both gaps up to swapping, which is rotation. The next question is therefore constant under that answer. The equal-gap branch still has another test whenever k + 1 < m. This gives m successive separations by one repeated template. [Lean](Spool.lean) verified the gap arithmetic and uniqueness given the two-gap reduction. The correspondence to cyclic spectra is the argument above.

## Which questions genuinely combined information?

Post hoc, no further trials. The [analysis](spool_proof.py) projects each known shorter spectrum onto the relevant unresolved junctions. For any assignment it keeps all other junctions as free hubs. Balance is fixed by the margins, so connected support is equivalent to existence of a completing Euler tour. Every listed possibility is realizable. For every first live test, ask whether any single count determines its answer over all those possibilities. The prospective pair restricts potential substitutes to words whose counts differ on that pair. At one junction all four counts are affine functions with slope ±1 in the same parameter, so checking one per junction suffices. Lean verified the local identities.

| First questions only | Source | Board |
|---|---:|---:|
| Measured widths across streams | 255 | 197 |
| Require more than a single word count | 98 | 133 |
| Longest linked chain requiring multiple words throughout | 1 | 3 |
| Same partition as entropy | 252 | 191 |
| Incomparable with entropy | 3 | 6 |
| Answer unavailable from any one control's first reply | 3 | 6 |
| Longest chain with that last property | 1 | 1 |

Information equivalence means either answer can be computed from the other using the known prior spectrum. On the nine incomparable cases, neither answer determined the other. These comparisons cover the first question at each paid width. They do not compare arbitrary programs on the two complete transcripts. The seventh board stream, originating in COMPASS-20261215114633, had three linked compound questions at widths 3, 4 and 5. Entropy recovered all three distinctions.

## The architectural obstruction

Let S be the complete count vector at the last certified width. Marginalization reconstructs every earlier count. Every previous binary predicate answer is a sum of such counts. Given a fixed deterministic controller, replaying those answers reconstructs its whole history, including its private choices. Conversely every strategy entering the next width must already know S. Hence all successful strategies enter with **exactly the same feasible population** and the same available raw operations. This conclusion holds for any number of widths under the specified certification contract. Caches can still affect computation.

A question can save releases inside one width. The contract erases the opportunity for one strategy to carry a strictly richer set of observations across completed widths. For a future test, let decisions irreversibly affect which joint observations remain available. Hold the initial evidence, physical operations and budget fixed. Compare the future experiments still possible after different actions and require the learner to predict the loss before committing. Merely increasing the width would preserve this obstruction.

## Replay

Run beside this report.

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_spool.py check
../../../../../../.venv-linux/bin/python -B -W error spool_proof.py
```
