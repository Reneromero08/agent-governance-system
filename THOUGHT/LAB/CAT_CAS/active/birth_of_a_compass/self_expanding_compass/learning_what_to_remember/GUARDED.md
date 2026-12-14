# A reader that checks when its rules apply

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons

Reader thirteen made **zero false deductions** on 48 new panels
where the same action name could yield different information in
the two positions. Reader twelve made 1,488 on 23 of those panels.
The cost of checking matters. The new reader missed fewer choices
in total but lost to the previous reader on 18 panels and solved
only one perfectly. The [test](GUARD_PLAN.md) was frozen at
`ba24a0493` after development and before transfer.

## What changed

A good pair of instruments distinguishes every two fixtures whose
required votes differ. Suppose the first instrument at name i can
reconstruct the reading of the second instrument at i. If the pair
(i,i) succeeds, the first instrument suffices alone. Any second
instrument now works. The converse direction requires a different
check. More generally, exchanging the order of (i,j) after a success
requires the new readings to determine the old ones. After a failure
the reverse implication suffices. These one-way conditions explain
why full equality can discard useful deductions.

The [twelfth instruction](REPORT.md) had treated those deductions
as unconditional after a small pilot. On new rehearsal data it made
148 errors. For each of its six nontrivial implications, the learner
generated the possible two-fixture disagreements, respecting repeated
uses of a sensor, and searched for conditions excluding all faults.
Across 1,024 combinations of shortest conditions, the cheapest joint
solution reused two directional checks per name. Its selected schedule
tries diagonals first. On 24 validation panels it reduced 181 wrong
predictions to zero. It missed 915 choices versus 2,321 for direct
sampling and 1,836 for requiring both directions everywhere.

We supplied the sensor comparison, the counterexample representation,
the conjunction language, four schedules and the decision to test for
role changes. The reader chose the conditions, their directions and
the order of acquisition. It [wrote](requirements.holo) the seven
bytes `[1,4,3,99,201,6,2]` into inherited EIGEN_BUDDY weights and
[reopened](reader13.holo) them. This is a conditional repair with
supplied access. The reader has yet to build that access for itself.

## Equal return-bit budgets

In the main comparison each arm could spend half the square table
on any permitted one-bit answers. Each plan was [sealed](guarded.holo)
before scoring. With as many messages as actions there is no forced
storage loss. A miss means a failed action ranked above a successful
one in a two-action menu. There were 1,181,316 attainable menus.

| Procedure | False facts | Misses | Unresolved | Paid | New wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reader twelve | 1,488 | 111,353 | 23,009 | 38,636 | 30 / 18 |
| Direct with pilot | 0 | 171,418 | 39,168 | 39,168 | 45 / 3 |
| Direct diagonals first | 0 | 173,022 | 39,168 | 39,168 | 45 / 3 |
| Both directions required | 0 | 116,412 | 29,060 | 39,168 | 47 / 0 |
| Hand check on successful diagonals | 0 | 134,568 | 32,523 | 39,168 | 43 / 5 |
| Reader thirteen | 0 | 70,558 | 19,843 | 39,154 | — |

Wins and losses count panels with strictly fewer or more missed menus
for reader thirteen relative to each row. It paid for 3,456 sensor
comparisons and 35,698 task trials. Those plus 22,795 verified
deductions and 19,843 unknowns account for all 78,336 positions.
The unknown flag remains distinct from a negative answer, although
both receive the same ranking treatment.

The aggregate reduction in misses was 36.6% relative to reader
twelve. Almost all of it came from parity panels (71,716 to 31,687).
Rings moved from 39,637 to 38,871. At 16 and 24 actions the old
reader had fewer misses. At 40 and 64 actions the new one won in
aggregate. At 15% change probability it lost in aggregate. With the
larger cap the new reader missed 51,562 and solved eight perfectly.
See [raw scores and paired counts](guard_scores.holo).

## Where verification hurts

On unchanged instruments reader twelve solved 14 of 16 with 53
misses. Thirteen solved six with 4,818 misses. On every unchanged
ring the audited reader left exactly 5n positions unknown. It spent
2n on checks and n on diagonal readings. When no diagonal succeeds,
the remaining half-square minus 3n readings each settle two entries,
giving n + 2(n²/2 − 3n) = n² − 5n. Both readers solved 16 of 16
at the larger allowance. This is a reason to examine verification
cost separately from the validity of the rule.

On eight fresh unrelated ordered controls the new reader made zero
false deductions against 43 and missed 16,878 versus 21,333. The
cheap hand check did better with 16,636 misses. Repeating the eight
old controls reduced 167 false predictions to zero, with misses
falling from 3,188 to 2,538. The cheap hand check again won with
2,417. All controls shared the codebook procedure.

## What another question can buy

In the [constructed pair](guard_limit.py), three independent bits
x, u and v label eight fixtures. The old task needs x. One right
instrument reports (x,u), another reports x. Their positions can
be exchanged without changing any answer to any old question. A
single new check can distinguish the two devices because x alone
does not reconstruct (x,u). This difference matters later when
the task changes to u and the first probe is constant.

Replace the less detailed report with (x,v). Now the entire set of
nine original answers and 36 possible sensor comparisons is identical
on both devices. Yet the unique winning action for u is reversed.
No policy using only that old record can always choose correctly.
Distinguishing extra detail from its relevance to a future task
requires another source of information. This [witness](guard_limit.holo)
is separate from the learner's empirical results.

## Verification

The [cold replay](retention13.holo) checked all 1,325 protected
responses and 768 earlier written values. Maximum drift was below
9e-16. The rollback restored the parent bytes. FormalGen's statement
lock rejected a reversed premise. The Lean kernel checked [six
theorems](Guards.lean) without axioms. Each premise has a concrete
counterexample if omitted from its selected conjunction. These are
conditional mathematical results. The proof does not cover the
Python acquisition code or prove the search globally optimal.

The [separate verifier](guard_verify.py) reconstructs each paid
bit, independently closes the measured facts, compares that closure
to the saved reader predictions, checks the nonzero tape loan and
counts every menu reversal. Run `python -B run_guards.py check`
from this directory with the Lab Python and Lean 4.35. The sealed
worlds share a designer. Authorship-independent testing and
end-to-end resource advantage remain open. None of the test records
or old failures may enter subsequent fitting.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the audit, pending possibilities and known deductions, read, undo and verify SHA-256 restoration
repro: python -B run_guards.py check
hardware dependency: none
