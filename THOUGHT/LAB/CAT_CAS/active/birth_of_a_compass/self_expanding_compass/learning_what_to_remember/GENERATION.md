# Reader 27 constructs the next question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions

**The invariant helps during construction.** On 480 fresh devices it
earned 204 guarantees against 177 with the same rule delayed until a
question was finished. There were 28 wins and one loss. Neon earned
203 guarantees and answered one more actual device. The registered
criterion for parity with Neon failed. Results are conditional on a
supplied opening. The software meters and all forecasts passed.

## What was discovered

Starting from reader 26, the Compass used its earlier cost per
remaining answer to score partial questions. In 1,322 small virtual
games, 1,170 had some winning completion if future sensors could
partition labels freely. Of 270 arithmetic expressions, 115 kept all
1,170. One pruned the most failures, 120 of 152. It debits a remaining
error on every uncertain prediction in **both** hypothetical children,
then rejects a prefix if the larger of the two costs exceeds the
available replies after this question. On a definite prediction, only
the disagreeing child spends an error.

For a given reply, this optimistic calculation can only shrink the
cost. It may use mutually incompatible completions for different
worlds. Even under that advantage, a child exceeding capacity cannot
be repaired by completing the question. [Generation.lean](Generation.lean)
checks that implication for any valid forced predictions, grouping
and horizon. [CapacityRule.lean](CapacityRule.lean) supplies the earlier
necessary condition. Neither proves a winning strategy when the test
passes. In 80 fresh tight games, 19,280 partial assignments had legal
completions. The veto spared all 13,539 with a completion passing both
child tests. It excluded 4,037, including 2,872 unfinished assignments.
Another 1,704 had no such completion but escaped. The initial compiler
audit alone was one-sided, with all 16,384 comparisons overloaded.

The observer tried 78 traversals on 96 internal histories. It retained
three prefixes, assigning names with the most live small worlds first.
It uses the learned bound to rank and prune, with a fallback if all
survivors are rejected. The beam can drop a winning option. No beam
failure licenses a global impossibility claim. I supplied the partial
mask language, arithmetic operators, ranking options, beam machinery,
virtual games and update mechanism. Neon had already used the child
test on complete masks. No Neon decisions entered the fit.

## Prospective results

The [protocol](GENERATION_TRIAL.md), test and reader were frozen at
ea16a4e9b. Every device had some small target still possible. A guarantee
means resolving every possible small support under every allowed future
inversion. The second score counts actual resolved devices of any size.
All methods made zero incorrect claims. Each had up to four follow-ups.

| Method | Guarantees | Resolved | Paid follow-ups |
| --- | ---: | ---: | ---: |
| Construct with the bound | 204 | 318 | 1,523 |
| Remove the bound during ranking | 175 | 314 | 1,502 |
| Delay it to completion | 177 | 312 | 1,515 |
| Up to six random masks | 54 | 229 | 1,729 |
| Up to 6n random masks | 193 | 320 | 1,569 |
| Neon Wave 15 | 203 | 319 | 1,521 |

Against the larger draw control the generator won 12 guarantees
and lost one. It won 12 actual resolutions and lost 14. Against Neon
it won four guarantees and lost three, and won 17 actual resolutions
and lost 18. In the separate three-step exact check at size eight the
generator and Neon both achieved 23/23 feasible guarantees on 96 roots.
On the earlier reader 25 panel, four-step guarantees were 193 here,
194 for Neon and 166 for the original reader. These are matched counts,
with no population-level superiority claim.

| Names | Guaranteed of 96 | All extensions per decision | Finished masks per decision | Legal masks before exclusions |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 44 | 39.89 | 5.37 | 254 |
| 9 | 40 | 45.95 | 5.48 | 510 |
| 10 | 38 | 52.67 | 5.61 | 1,022 |
| 11 | 38 | 57.91 | 5.60 | 2,046 |
| 12 | 44 | 63.98 | 5.59 | 4,094 |

Actual decisions scored 71,157 partial assignments and 8,425 complete
questions. They flagged 4,536 partials and 537 completions. Fallback
can continue a flagged branch. The bound of 6n covers scored extensions
only. Bit operations depend on the live family, ordering takes additional
work, and both the paid opening and the external grader still use dense
tables. Total runtime has no linear guarantee.

## Where the rule stops

Of 276 missed guarantees, 182 were excluded at the root. Another 94
passed the root bound. In three of those, seeds 95198028, 95198095
and 95199090, Neon supplied a winning strategy. Keep these as evidence
of an avoidable loss, excluded from fitting. There is no inference that
all 94 are recoverable. The [receipt](score27.holo) retains the families,
traces, paired outcomes and tree digests for exact reconstruction.

The EIGEN_BUDDY edit changed all 896 permitted weights. First 1,325
legacy responses drifted by at most 6.67e-16, the next 1,408 were
unchanged and the 256 newer responses drifted by at most 8.89e-16.
Rollback restored reader 26 exactly. All 48 single-digit corruptions
tested were rejected. The live FormalGen check validated the statement
lock and Lean dependencies. Archived history ran separately. Check
[training](discover27.holo), [rule](rule27.holo) and [history](first27.holo)
with the replay command above.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_generation.py check
hardware dependency: none
