# A wave that agrees everywhere we looked

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision

Research-Gate: diagnostic counterexample on the exact sampled locations. No optimization.

Take the weight-52 row. Its native argument is u=s+25 and its center is s=1. The base cusp form F=Δ E₆⁶ E₄ has a₁=1. Its central value is nonzero by the Mellin integral. At imaginary arguments Δ and E₄ are positive, and E₆⁶ is nonnegative and positive near the cusp. We can exhibit two different limits on continuation.

## Same observed values as the test

Set X=2^(1−s). The normalized old copy Dⱼ(z)=2^(26j) F(2ʲz) has Dirichlet series Xʲ L(F,u). In the span of these copies at ambient level 2ᴱ, a polynomial in X of degree at most E multiplies the original L-function. Terms from j≥2 change no squarefree coefficient.

Take all 60 first-bank and 70 second-bank positions, the four new questions and their four reflected targets. Add the reciprocal X for every sample by reflecting s to 2−s. [Direct check](obstruction.py) gives 138 distinct original positions and 148 distinct nonzero X values after closure, none equal to 1. They form 74 reciprocal pairs. Ball bounds separate all roots and exclude zeros of the base at every original location. Define

    Q(X) = X² ∏ (X−a)(X−1/a)      over the 74 pairs.

Then Q(1)≠0 and Q(X)=X¹⁵² Q(1/X). The new old combination with multiplier

    1 − Q(X)/Q(1)

has the very same 138 values as F, all the same squarefree coefficients, and a zero at the center. This construction changes the allowed level and does not preserve the original global reflection equation. Indeed Q′(1)=76Q(1) by reciprocity, so the new central zero is simple. That excludes the original even reflection sign. This is an exact obstruction even if the stored intervals were arbitrarily narrow.

## Same reflection equation, same squarefree data, different central answer

On the *same grid*, take instead the two polynomials

    1+X¹⁵²                 and                 1+X¹⁵²−2Q(X)/Q(1).

These generate a second experiment. Their common sampled values need not be the original level-one readings. Both obey the same reflection law at ambient level 2¹⁵² and have identical squarefree data. Fricke exchanges Dⱼ with D_(E−j) by substitution, so palindromic coefficients imply sign + in this convention. See the [old-space proof](../prime_interactions/FRICKE.md). The central multipliers are 2 and 0.

The exponent 152 is sharp for this grid, this one old-copy span and positive Fricke sign. Equality on squarefree indices forces the coefficients at j=0,1 of a difference to vanish by testing 1 and 2. Palindromicity removes the last two as well. After division by X² there is room for degree at most E−4. Equality at the observations forces 148 roots including the reciprocals. Hence E≥152 for a nonzero difference. At equality that ambiguity is one-dimensional. One more central measurement resolves it. The same proof for m distinct nonspecial reciprocal pairs gives the threshold 2m+4.

These are genuine holomorphic old combinations with arbitrary complex coefficients. The exponent concerns ambient level, not primitive conductor. No ambiguity is exhibited between two normalized primitive eigenforms at fixed conductor. The certificate counts positions from the frozen channel only. Wider prior information, such as a small level cap, excludes these alternatives.

Carrier: software_orbit
Geometry: recurrence on reflected ratios and its periodic ambiguity
Tape-native loop: shuffle banks, infer law, seal forecasts, compare new values and independent phase factors
Repro: bash replay.sh
Hardware dependency: none
