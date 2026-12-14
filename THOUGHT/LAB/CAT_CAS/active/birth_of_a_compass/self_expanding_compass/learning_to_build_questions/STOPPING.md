# Knowing when another tap can still help

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface

The [fifth test](PRICING.md) left 50 interval cases unresolved.
Exploratory changes to tap order and stopping both worked on the
same two devices. The [sixth test](STOP_METHOD.md) isolates stopping.
Its sensor, development data and test data are independent of the
paid sessions and the learner never trains on the 50 or earlier 157.

## A counterexample from the reader's own search

The learner sampled eight-row incidence tables until continuing the
old prefix search solved a whole table the early stop left open.
At attempt 571 it [saved](training6.holo) a nine-button example
with three observations available. In zero-based order the candidate
prefixes grew through buttons 1, 2, 0, 3. Their hit counts were
**1, 2, 2, 4**. The third button had no new hits. Quitting there
left the best available split at 3 versus 5. With two bits left,
one side already had more possibilities than possible transcripts.

The old plan resolved six of eight. The fourth button in the sequence
gave the necessary 4 versus 4 split. Full scanning and the new guard
resolved all eight in three readings each. Their plans matched. They
tried 15 and 7 prefix extensions respectively and took 109 and 97
counted planning operations. This is a found failure witness. The
search for it cost additional work and gives no estimate of prevalence.

## The rule it learned

The earlier Boolean instruction is OR. The learner generated possible
future hits from that truth table, allowing a new independent bit on
each row, and took the transitive closure. It labeled 136 size and hit
pairs on two through seventeen rows according to whether another
prefix could outrank the current prefix. Of 343 integer inequalities
`a k + b >= c n`, with coefficients from -3 through 3, one survived.
Seven examples suffice to isolate it. For k hits among n remaining
possibilities, the condition is **2k + 1 ≥ n**.

The inherited split score is k times (n minus k). OR cannot reduce
the hit count. [Lean](Stopping.lean) checks that after this threshold
no larger hit count earns more. The only possible larger tie is the
upper half of an odd split, which loses the existing tie break.
At the same hit count a longer prefix also loses to its own prefix.
Below the threshold, one more hit would improve the score if reachable.
Specific banks can make that extra hit impossible. The proof concerns
one ordered sequence of candidates. It gives no global optimality
claim about trees or button order. [FormalGen](prove_stop.py) locked
the statement and rejected a changed threshold. Comparing the actual
trees and playing each row tests the link to executable behavior.

We supplied the counterexample search, symbolic predicate family,
test for useful continuations, option to restore a solved parent
and the proof. The learner found a failure, inferred the threshold
and installed it through 768 Jacobian rows on the 1,536 permitted
coefficients. Cold recovery from [the weights](reader6.holo)
checked rollback and [preserved](retention6.holo) 1,325 archived
and 320 earlier written responses. Maximum drift was below 9e-16.

## Prospective comparison

The reader, proof and evaluation were sealed at `a39b966e`.
The first evaluator invocation raised a missing key on the singleton
control before reporting any bank. Commit `35462835` counts that
absent extension counter as zero. The learner, generators, deadlines,
controls and scoring rules were unchanged. The rerun and its check
use the same bytes.

The [transfer receipt](test6.holo) covers 10,927 rows across 40
sparse incidence banks, ten nested banks and five interval banks.
No bank was removed. We compared the same physical limits and
accounted separately for extra search. A complete bank requires
every row. The table shows the stand-alone cost for each constructor.
Work counts column inspections, prefix extensions and offers.

| Constructor | Complete of 55 | Unresolved rows | Extensions | Work |
| --- | ---: | ---: | ---: | ---: |
| Old stopping rule | 31 | 1,662 | 30,886 | 2,670,729 |
| Balanced input order | 24 | 1,033 | 17,119 | 2,970,787 |
| Decreasing support | 29 | 454 | 13,253 | 3,049,189 |
| Full increasing prefix | 38 | 60 | 81,127 | 3,218,790 |
| Wait for at least half | 38 | 60 | 35,219 | 3,142,353 |
| Learned cutoff | 38 | 60 | 32,844 | 3,137,620 |

All 55 learned trees matched the full scan by hash, as did the simple
halfway rule. The learned cutoff saves 59.5% of full-scan extensions
and 2.52% of total counted work. Its advantage over the simple rule
is 4,733 operations. It increases work over the old heuristic.

**The deployed procedure has an additional constraint.** Keep a
solved parent. Retry a failed bank and accept only a complete repair.
This raised complete banks from 31 to 38, four additional sparse and
three additional interval banks. It left 511 rows unresolved versus
1,662 before the change. The earlier planning stages used 3,758,417
operations and the retry used 2,204,801. Retrying with the full
prefix would have cost 2,256,826 and a simple halfway rule 2,208,703.
Of 38 complete banks, 13 then admitted cheaper trees using the fifth
procedure with a supplied concentrated histogram.

Why retain 511 rows when the stand-alone procedure missed 60?
On the 17 still incomplete banks the alternative recovered 462
rows, lost 11 previously resolved rows and shared 49 misses. Simply
accepting a smaller error count can erase an earlier skill. Requiring
a strict subset of the parent's misses would admit five more partial
updates and leave 248 unresolved rows. That comparison is retrospective.

On the two exposed interval banks, both earlier tree hashes matched.
The new stop resolved 385/385 in at most 11 probes and 513/513 in at
most 12. Full scanning took 2,447 and 3,376 extensions, the learned
guard took 934 and 1,313. These banks are excluded from the 55.

## The next limit

All 17 remaining banks sit at exact binary capacity. With 2^d
possibilities and d binary questions, each first answer can cover
at most 2^(d-1) rows. Thus every successful split must be even,
recursively. An attractive prefix can overshoot that requirement.

A [separate exploratory solver](tight_cases.py) tried constructing
only exact halves and skipped taps that overshot. It can change the
starting tap, backtrack, and enumerate all balanced target sets for
residuals up to 16 rows. **All 17 banks have solutions.** The first
exact split offered at every node sufficed. Independent execution
checked all 1,888 addresses, every possible reply sequence and the
original deadlines. There were 1,871 internal nodes, 1,871 branch
attempts, 299,634 column inspections and 6,507 extensions. No fallback
enumeration or backtracking was needed. The six-button negative
control from the fourth study rejected all 12,870 candidate halves
of its 16 rows. [The evidence](tight.holo) includes the trees and
both sides of the earlier partial repairs.

This search was supplied after seeing the failures. Those rescues
belong to the diagnostic solver. The sixth reader remains at 38/55.
Next test whether the learner can infer when it must discard a
proposed extension yet retain the prefix, subject to the remaining
capacity of each branch. Use fresh development data and preserve
the historical cases for replay only.

Run `python -B run_stop.py check` followed by
`python -B tight_cases.py check` with the Lab environment and Lean
4.35. Fitting, proof, weight replay and transfer run in separate
processes.

carrier: catalytic_tape
geometry: successive partitions of all possible observation histories
tape-native loop: borrow nonzero bytes, XOR in the program and surviving classes, extract, reverse and verify SHA-256 restoration
repro: python -B run_stop.py check
hardware dependency: none
