# A measurement rule can disappear from the very histories it generates

FRAME: readout
OFF-FRAME: sign measurements with a bounded analog input
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_vernier.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a recursive experiment generator from rejected controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact normalized signals in software, no hardware claim

Research-Gate: diagnostic rule identification and all-policy theorem after compass-counterfactual/066

[Protocol](VERNIER_TEST.md) 44f3e101b · [Inducer](vernier.py) and [audit](audit_vernier.py) 58a057bc8 · [Program](vernier.holo) and [ledger](vernier_ledger.json) 9836310b0 · [Previous result](carillon.md)

**The Compass identified the determinant in a rule for authorizing new comparisons. Its own full measurement policy then made the determinant invisible.** Every live state had determinant one. A simpler rule that omits the determinant matches every deployed experiment forever. One sparse history separates them.

This was a preregistered theorem and synthesis test. An analytic rival already receives all safe comparisons in parallel, the ceiling on access. No speedup, optimization round or promotion. The earlier competitive stop stands.

## What the learner did

Two positive signals have sum one. A comparison returns just the sign of u x − v y. The magnitude must stay within g on every pair still consistent with the evidence. We want an actual zero on a nonzero comparison, which identifies the exact ratio. A threshold passed over by every previous observation can become legal once another measurement has narrowed the possibilities.

The two boundary directions are (a,b) and (c,d), ordered by normalized x. The apparatus supplies the pair of positive residuals

    L = b x − a y
    R = c y − d x.

The controller can subtract n copies of R from m copies of L. It receives hypothetical vetoes during calibration. We supplied this grammar, the interval representation, the family of sparse polynomial inequalities, the port exchange for the second bound, and full parallel acquisition. The learner chose terms and signs within that family. It had no area feature or preselected successful terms. No neural update or change to EIGEN_HOLO or FormalGen.

From 742 calibration labels including 160 approvals, the first mismatches successively reduced the 87,440 candidate rules to

    48,175 → 4,358 → 1,422 → 234 → 147 → 26 → 6 → 2 → 1.

These nine corrections suffice to rebuild the same rule cold. All nine occurred at g = 1. Access to the entire calibration table for finding disagreements was supplied. The nine certify the result within this library. Training cost includes the entire table.

The surviving rule and its reflection are

    Δ = bc − ad
    m Δ ≤ g(c+d)       n Δ ≤ g(a+b).

It matched both direct limits on all 2,664 cone and gain cases including gains 3 and 5. This census includes training geometry. The shallow calibration left 234 candidates and chose m ≤ g(1+d). Its two caps disagreed on 2,604 cases. That shallow rule differs from the stronger determinant-free rival examined below.

## A failure that matters

On the interval 1/4 < x < 2/5 the rays are (1,3),(2,3), so Δ = 3. At g = 1, the proposed 2L − R equals 9x − 4y. At the upper endpoint it reaches 6/5. The rule learned from the full calibration rejects it. The shortcut m ≤ c+d admits it. This very rejection was correction five.

The interval is reachable without discarding any readings. Ask about 1/2, then 1/4, then 2/5 on the branch containing 9/25. All three queries are safe when issued. Requesting the entire second batch would also have compared against 1/3. That extra answer eliminates the diagnostic interval.

A second failure goes deeper. **5x − 3y** is a legal comparison on this interval, with values from −1 to 1/5. Every integer combination of the two residuals has its x coefficient divisible by three. The smallest such row with this threshold is 15x − 9y, which leaves the allowed range. Thus the exact rule for certifying combinations still misses an experiment. Allowing exact division before issuing the query would fix this example. Retaining the original wires and compiling 5x − 3y directly also works. This is a failure of a two-residual grammar, with zero evidence of an irreplaceable physical resource.

After scoring, [the check](vernier_proof.py) found that just three full batches on the direction x = 9/25 expose every endpoint needed for the nine corrections. They do not give the calibration labels. Counterfactual intervals, including intervals inconsistent with the actual signs, and a range checker are still required. This suggests testing whether a learner can decide which of its own old observations to omit **in a hypothetical test** while preserving its entire physical record.

## Exact access on the sealed panels

| Archive used for input bytes | Files | Distinct directions | Gain | Rounds per file and frequencies | Exposures | Peak per file |
|---|---:|---:|---:|---|---:|---:|
| FormalGen Lean files | 18 | 16 | 1 | 3 × 1, 4 × 15, 5 × 2 | 701 | 64 |
| EIGEN_HOLO Python files | 64 | 54 | 3 | 1 × 3, 2 × 30, 3 × 31 | 24,969 | 1,954 |

All 82 files yielded exact zeros, with 66 distinct directions overall. File byte counts supply test ratios only. The first panel exhausted the available distinct blobs. These are software fixtures, with no inference about natural signals or either project's operation. Thresholds, signs, source paths and inputs replay from the ledger and pinned Git history.

The 229 batches contain 147 transitions. In every transition **every informative comparison in the next menu would have been out of range before the last batch**. That covers 25,204 of 25,670 exposures. Cold compilation from the raw signed history and independent enumeration reproduced every menu. The analytic rival tied every round and every exposure. A single batch contained up to 1,921 comparisons. No claim of minimum exposure count.

Example from ErasurePoint.lean, with reduced ratio 2 to 15. The first four batches have 1, 2, 4 and 8 questions. The fifth can ask 49, including 15x − 2y. On the fourth input interval 0 < x < 1/8 this comparison can approach −2. On the fifth interval 1/9 < x < 1/8 it is safe. No earlier policy could have certified that comparison on this input with the same gain and fewer feedback rounds.

## Why the gains are real and the determinant disappears

Write A = a+b, B = c+d. The magnitude of a linear form on this interval is bounded precisely by its two limiting endpoint magnitudes. For mL − nR these are nΔ/A and mΔ/B. This proves the learned rule for all positive gains and ordered cones. Conversely any interior primitive comparison has positive integers i = uc−vd, j = vb−ua and

    iL − jR = Δ (u x − v y).

When Δ = 1 this gives a complete integer basis. Hence the full menu consists of all coprime pairs 1 ≤ m ≤ gB and 1 ≤ n ≤ gA. The independent rival instead searches raw rows by their denominator q = u+v. The interval width is Δ/(AB). Safety bounds q by 2gAB/Δ. For each q check strict interior and both endpoint inequalities directly.

**Closure proof.** Include the two primitive axes and sort the primitive pairs in this rectangle by angle. Adjacent pairs have determinant one. To see this, if a neighboring pair had determinant greater than one, its half-open fundamental parallelogram would contain a nonzero lattice point. Primitivity excludes the two rays. Either that point or its reflection through the parallelogram center lies inside the triangle with vertices zero and the two pairs, including the opposite edge. Dividing by its coordinate gcd gives an intermediate primitive pair inside the rectangle, a contradiction. The lattice count follows by an integer determinant-one change of basis taking the first primitive pair to (1,0), leaving one representative at each integer height below the determinant. The linear map to actual threshold rays multiplies every determinant by the old Δ. The initial axes have Δ = 1. Every full batch therefore leaves adjacent boundary rays with Δ = 1 unless a zero already ended the task.

Consequently m ≤ gB and n ≤ gA reproduce every deployment, even at untested depths. No observations restricted to these states can distinguish that rule from the learned determinant law. An external range check on sparse hypothetical states can. Success in the full policy hides the reason a more general rule works.

**Earliest access.** Every legal informative integer comparison has the same threshold as a primitive legal one. The full menu includes all of them. Its interval after one batch is contained in that of every competitor on the same signal. Induct on batch number. Any comparison legal throughout the rival interval is legal on the narrower full interval. It either has an already determined sign there or appears in its full menu. This proves containment even against arbitrary redesign, grouping or recompilation. A rival cannot force a zero earlier. The argument assumes all positive real inputs are possible and no free observation of magnitude. It would fail if the archive values themselves were public during acquisition.

## How far can the next experiment reach?

For gain one, a threshold has denominator q = mA+nB ≤ 2AB. Because adjacent primitive rays have determinant one, A and B are coprime. The corner (m,n) = (B,A) is primitive and realizes q = 2AB. The two neighbors of this corner in the rectangle have complementary coordinates adding to (B,A). Indeed take its immediate predecessor and subtract it from the corner. This gives a nonnegative determinant-one successor. No intermediate lattice point fits since any one would be a positive integer combination including the corner. This argument includes axis neighbors.

One neighbor has denominator at least AB. Follow that gap. The product P of the new endpoint denominators satisfies P' ≥ 2P². The trivial upper bound is P' ≤ 4P². Starting with P = 1 gives doubly exponential growth of accessible denominator along a nested path. Every finite prefix has a nonempty interval. This is reach at unlimited parallel expense.

At the edge the fastest possible shrinkage is much slower. In (0,1/M) a threshold v/q has v ≤ 1 by safety at zero and q ≤ 2M by safety at the other end. The smallest threshold is 1/(2M). Starting at M = 1 shows that 1/N needs at least ceil(log₂ N) rounds, attained for powers of two. For general primitive denominator N, ordinary dyadic bisection is safe. At width 1/2ʲ the integer midpoint row has magnitude at most one throughout that cell. After ceil(log₂ N) such steps the target row is safe since its slope is N and the remaining interval has width at most 1/N. A serial observer without N can maintain a dyadic cell separately. After each bisection, try the smallest-denominator rational still consistent with all signs if its row is safe, then continue dyadic refinement even when this extra test fails. A previously determined bisection sign costs no exposure. By step j = ceil(2 log₂ N) + 1 the dyadic width is below 1/N². No other rational with denominator at most N fits by cross multiplication, so the extra test now succeeds if the target has survived. This uses at most 2j exposures and gives a simple low-cost bypass when rounds are less important.

[Lean](Vernier.lean) and FormalGen check the endpoint identities, inverse, determinant multiplication, determinant-one equivalence and sparse counterexample. The closure, round and growth arguments above are written proofs.

## Replay

From this folder with the pinned archive and toolchain available, run

```bash
python_bin="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$python_bin" -B -W error audit_vernier.py check
"$python_bin" -B -W error vernier_proof.py
```

The census used 0.36 process CPU seconds, 4.44 seconds elapsed and 388,120 KiB peak RSS. The restored packet is 2,414 bytes and the ledger 57,459 bytes. Replay reproduced both. Formal proof and retrospective checks are separate.
