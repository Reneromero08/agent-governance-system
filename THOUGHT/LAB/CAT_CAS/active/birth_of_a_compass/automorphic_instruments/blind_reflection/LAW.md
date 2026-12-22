# A candidate can name its own blind spots

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale

Research-Gate: diagnostic identifiability theorem and proof check. The adaptive bound below was derived after the [numerical test](REPORT.md). It makes no claim that a new three-mask experiment took place.

## What is supplied

The observer has real coefficients, a critical line, a finite gamma family, an integer scale ceiling and a local independence assumption. In detail, for some even k between 12 and 34, r=(k−1)/2 and D≤512,

    Λ(s) = (√D / (2π))^s Γ(s+r) L(s) = η Λ(1−s),   η ∈ {−1,1}.

At any prime p outside D, L divided by the p-depleted gas Hₚ is periodic under s → s+2πi/log p. A Dirichlet factor in powers of p gives this on a right half-plane, then continuation preserves it. Nothing is required at a divisor of D. All masks refer to the same wave. This assumption matters independently of any precision issue, as shown by the [crossed-wave construction](../spatial_binding/REPORT.md).

## A measurement that can veto a scale

At t, t+T and t+2T on the critical line, T=2π/log p, form

    b(t) = (2π)^(−it) Γ(1/2+r+it) Hₚ(1/2+it),
    V(t) = b(t)/conj b(t).

When the samples are nonzero and p does not divide D, both successive ratios V(t)/V(t+T) must equal exp(iT log D). This follows by substitution in the reflection and cancellation of the periodic factor as in the [clock proof](../two_masks/CLOCK.md). For fixed k two p-free scales at the same phase would have ratio p to an integer power. Both being p-free forces equality. The repeated ratio tests k independently of the scale. The reader keeps all compatible weight/scale labels and treats a zero-containing observation or multiple labels as an abstention. A definite nonreturn rules out all p-free candidates. Neither a sector of the complex plane nor a sign of the imaginary part is discarded.

Abstract each usable return to one label or a definite nonreturn. A law survives a probe exactly when p divides its scale **or** it equals the label. The following guarantees require correct single-valued labels outside D. An uncertain clock cannot be counted toward the guarantee.

## Exact worst-case cost in this reply model

A fixed set separates all laws iff every two distinct laws have a tested prime dividing neither scale. Such a prime forces different labels. Conversely if every prime divides at least one scale, answer with the unexcused law wherever one exists. Both laws survive. [Lean](Masks.lean) checks this equivalence for arbitrary excusal sets.

For a set of distinct primes, the obstruction is precisely a partition into two blocks each of product at most 512. Assign each prime to a scale that it divides. Conversely take the two block products as scales. Thus product above 512² suffices but is not necessary. Among primes through 17 the only six-mask solution is 3,5,7,11,13,17. Their product is 255255, below 512². No divisor from 499 through 512 splits that product into two small enough factors. Even the largest five primes can be partitioned as 5·7·11 and 13·17. Replacing prime factors with smaller ones preserves feasibility. The [enumeration](coverage.json) checks every subset two ways.

**With feedback, three are necessary and sufficient.** Ask 17 and 13. Retain the surviving scales, even if several weights survive at one scale. Ask a prime among 3,5,7,11 dividing none of them. This last measurement is guaranteed to be clean. Here is why such a prime exists.

- Every survivor is either 221 or 442, or among the two reported scales. Neither 221 nor 442 uses any of the four options.
- A single reported scale cannot contain all four primes because 3·5·7·11=1155>512.
- For distinct reported scales that both survive, the reply at 17 must have scale 13a with a≤39. The other has scale 17b with b≤30. Covering all four options requires a split of 1155 between 39 and 30. The smaller block would need product at least 1155/39 and at most 30. The only integer is 30 and it does not divide 1155.

The formal proof covers even unphysical replies and every integer pair of reported scales from 0 through 512, including 0 for nonreturn. [Independent bit-set check](cover.py) enumerates 263,169 pairs. It includes spurious labels that name their own mask as a divisor. The result does not require such labels to occur.

Two adaptive masks cannot suffice. Follow any deterministic strategy on an undilated wave, and let J be the product of the distinct primes it used. Then J≤221. Multiplying L by 1+J^(1/2−s) leaves both depleted series exactly unchanged and raises the level-one reflection scale from 1 to J. Hence even the choice of the second query agrees. This uses genuine cusp combinations, not just arbitrary labels. More generally with no scale ceiling the same construction defeats any finite terminating list on that transcript. In contrast, the **six-mask fixed lower bound** allows arbitrary answers at exceptional primes. Simultaneous realizability of all those replies as analytic waves has not been proved. One prime above 512 would trivialize the abstract choice if that access were available.

## Why the predictions can be better determined than the weights

After determining the base and sign, the unknown real vector x contains one entry per nontrivial free divisor orbit under h ↔ D/h. At each position n, the contribution is linear, so the original complex gas measurements yield real equations Ax after subtracting known terms. Critically, a mask that failed to return can still give valid rows of A. Include a term h^(−it) only if p does not divide h, then add its signed partner if that partner is retained and distinct. Multiply by the depleted base value. No need to pretend the entire masked wave still satisfies reflection.

If T is any real test matrix with TA invertible, B=(TA)⁻¹T is a left inverse. For two compatible waves under complex disk error ε each real response coordinate differs by at most 2ε. A real target row l therefore has diameter bounded by

    2ε ‖l B‖₁.

Use the Euclidean combination for a complex target. [Dual audit](dual.py) uses the transpose of the midpoint matrix for T and encloses the solve with balls. For the square angle-only system use a rotation of each complex sample to its single known line, preserving the disk radius, then invert the scalar matrix. A maximizing perturbation for a coordinate is ε times the sign vector of its inverse row, applied in response space. Opposite choices about a common center are feasible for unrestricted real weights and have the same noisy observation. This is a worst-case witness for that subsystem. It need not match the specific stored ticks or satisfy the earlier masks.

Replacing ‖l B‖₁ by a weighted sum of separate coefficient uncertainties can erase enormous cancellation. The [diameter report](diameters.json) uses the response operators and discrete fits only. It never opens the truth key, the observations or predicted values. Its entries are rounded outward summaries of bounds. The label i is the index of the T₂ root in ascending order, not the T₃ branch label. A conditioning statement is conditional on correct discrete inference, normalizations and model membership.

Carrier: software_orbit
Geometry: reflection constraints at primes not dividing a candidate scale
Tape-native loop: ask a mask, eliminate illegal scales, read one selected local factor, reconstruct and challenge
Repro: bash replay.sh
Hardware dependency: none
