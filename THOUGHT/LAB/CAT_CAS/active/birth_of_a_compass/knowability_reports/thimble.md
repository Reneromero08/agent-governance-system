# One pair of measurements identifies a reusable elimination rule

FRAME: readout
OFF-FRAME: exact rational recovery of mixed vector measurements
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_thimble.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a reusable measurement update by replaying partial histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical sensor and software decoders, no hardware claim

Research-Gate: diagnostic theory and cross-family transfer after compass-counterfactual/066

[Protocol](THIMBLE_TEST.md) f9866e5ec · [Learner](thimble.py) and [checker](audit_thimble.py) 544a59abd · [Program](thimble.holo) and [ledger](thimble_ledger.json) 8685a6149 · [Vernier](vernier.md)

**Compass selected the Gauss–Jordan row update from a two-signal history. The frozen instruction recovered exactly the available individual signals on all 135 transfer matrices.** The same instruction won using just four live boundary pairs. Counterfactual replay changed what the evidence identified, with no change in deployed performance.

A stronger retrospective result explains the difference. Three programs work on the live pairs. One physical batch already contains a single pair that isolates the correct program among all 32,076 candidates, even with unbounded integer exponents. Both readings lie on the same side of the signal. They can never form its two live boundaries.

## What was learned

[Vernier](vernier.md) chose all safe integer sign comparisons on the normalized signal (9/25,16/25) for three rounds. Eight readings and the two original wires provided ten row handles. They remain in memory. The virtual question asks which rule can reconstruct both raw wires exactly if a new two-input installation receives any two of these handles in either order. The coefficients are known from the commanded comparisons. The learner never reconstructs analog magnitudes from a sign alone.

We provided the desired individual signals, a left-to-right sweep, the first unused row P with nonzero entry a in the current column, arithmetic on fractions, a grammar of signed monomials, the replay objective and the search order. The learner selected which other rows R to change, the scaling on P and both coefficients in the update of R. Its rule, where b is R's entry in that column, is

    P' = P/a
    R' = R − (b/a)P    on every other row with b ≠ 0.

Both updates use the old P. We supplied the loop in which this formula is useful. This is bounded symbolic synthesis of the local operation. It does not establish independent invention of elimination, experiments on physical devices or a neural weight update.

## What the failures taught

| Training contexts | Candidate library | Tested proposals | First-failure survivors | Result |
|---|---:|---:|---|---|
| All 90 ordered pairs | 32,076 | 5 | 2,366 → 204 → 51 → 24 | All pairs pass |
| Four live pairs | 32,076 | 3 | 2,366 → 3 | All live pairs pass |
| All pairs, no division | 4,732 | 3 | 288 → 24 → 0 | Exhausted |
| Live pairs, no division | 4,732 | 2 | 288 → 0 | Exhausted |

The first passing program ended the search. The 24 survivors fit the four failures used by the learner. The winner also passed the whole library of contexts. The other 23 had yet to face every context. Recompilation from just the failure log returned the same survivor lists. Full and short rational searches checked the proposed programs on 125 and 9 contexts respectively, in addition to filtering the candidate library at each failure.

The unrestricted integer check is separate. In 56 of 90 pairs at least one target is absent from the integer span, totaling 78 missing wires. Every trace without division is an integer combination, even with unlimited operations. All live pairs instead have determinant one, so unrestricted integer recovery works on them. Their integer search failure reflects the chosen instruction grammar. Restoring access to the original wires always bypasses the virtual restriction.

## Transfer without changing the instruction

The two winners and explicit analytic comparator produced identical register actions and trace hashes. The analytic rule shares the interpreter. An independent exact row-space reduction established the attainable units, and separate multiplication verified every emitted row on the original matrix. The use of archive bytes for matrix construction does not measure performance on the source projects' original tasks.

| Panel | Matrices | Exact sets of units | Isolated coordinates | Pivot steps | Peak rational bits |
|---|---:|---:|---:|---:|---:|
| Historical Carillon pieces | 7 | 7 | 86 | 152 | 617 |
| Fresh FORMULA text | 64 | 64 | 296 | 560 | 146 |
| Fresh CAT_CAS source | 64 | 64 | 296 | 560 | 143 |

All 56 original [Carillon](carillon.md) target decoders matched the stored rational coefficients. Another 30 nuisance coordinates were individually isolable. On the two fresh panels, eight source blobs apiece generated orders 3, 7, 11 and 16 with changed row or column order. Each matrix had a deficient partner. None of the 64 deficient versions admitted any individual unit row. These are total refusals. Partial availability is tested by the rectangular historical panel. Those 128 cases share 16 fresh source blobs.

The exact general argument is short. Each update is invertible, puts one in the current pivot and zeros everywhere else in that column. Previously selected columns remain unit columns since P is zero there. A skipped column has no unused row nonzero in it. At the end, unused rows are zero. The pivot columns force the coefficients of any desired unit in this spanning set. For a nonpivot target all coefficients must be zero, which fails. For a pivot target the only candidate is its pivot row itself. This explains why simply checking for unit rows is complete, even for rectangular matrices.

## What the learner's own history conceals

The retrospective [pair audit](thimble_proof.py) evaluates the two-row equations independently. Exactly three programs pass every live deployment. All use P/a and address all other rows. Their respective updates to R are

    R − (b/a)P        90 of 90
    aR − bP            40 of 90
    bP − aR            24 of 90.

On the live pair ((2,−1),(−1,1)) all three work. Reverse the input order and the last two recover −x in place of x. The simplest change in context already separates them. The actual search used its frozen ordering and landed on the correct program under either training regime. The evidence for uniqueness and the effect of training on output are different.

## A single witness even without the degree limit

This deduction followed scoring. It was found by the coordinator. The learner did not select this pair as a teaching example. In the third batch take memory handles 5 and 8,

    P = (−3, 2)       R = (−5, 4).

The actual readings of the oriented forms are 5/25 and 19/25. Both bound x from above. The determinant is −2. The independently evaluated bounded library gives just one passing rule. Here is why increasing the monomial degree cannot add another.

Let f(a) scale the pivot. Let H(a,b) and J(a,b) multiply the other row and pivot respectively in the broadcast. Each is zero or a signed monomial with integer exponents and coefficient ±1. The mask must update unused rows on the first step and used rows on the second. Otherwise one mixed row survives. All three multipliers must be nonzero. The first pivot remains mixed until the second step. The second pivot must produce the second unit since its second entry is nonzero. Its first entry must already be zero before its scaling.

1. Thus at (a,b) = (−3,−5) we need J/H = −5/3. Comparing the exponents of primes 3 and 5 in that rational number, then the sign, forces the function J/H = −b/a everywhere in the nonzero domain.
2. The second pivot is z = (2/3) H(−3,−5). Its power of two in the prime factorization is exactly one, allowing negative powers for rational numbers. The identity f(z)z = 1 therefore forces f(a) = 1/a as a function.
3. The normalized first row is now (1,−2/3). Its first entry must remain one. Write H(a,b) = ±aʳbˢ. In H(z,−2/3) = 1 the exponents of two and five give r+s = 0 and rs = 0, respectively. Thus r = s = 0, the sign is positive, and J = −b/a.

This proves uniqueness for the stated signed-monomial language, including unbounded integer exponents. Arbitrary coefficients, piecewise arithmetic or a different register schedule could defeat this identification. [Lean](Thimble.lean) checks the witness arithmetic, exponent implications and the local pivot identities. FormalGen verified the four locked statements and rejected the mutation. The valuation arguments and induction on pivot columns are written proofs.

## Cost, replay and limit

Setup used 2.22 CPU seconds of 8.70 process seconds, elapsed time 12.36 seconds, peak RSS 388,120 KiB. The sealed packet uses 4,173 bytes, the ledger 232,315 bytes. Replay matched both. The independent teaching-pair and proof checks are separate.

```bash
python_bin="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$python_bin" -B -W error audit_thimble.py check
"$python_bin" -B -W error thimble_proof.py
```

The strongest missing link is now specific. Can the learner find a decisive virtual deployment **before** receiving a correctness label for it, and use it to correct a wrong strategy that would otherwise transfer? The current winner was already first among the three live survivors. No extra invention link or competitive gain is credited.
