# Local changes of basis and one global orientation

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs

Research-Gate: diagnostic mathematical proof with explicit counterexamples to identification. No optimization. The [test](PLAN.md) uses a constructed family of genuine binary theta series. The heat calculation was added after the main scores.

## Why one field can conceal many waves

Fix a squarefree integer a>1 with k distinct prime factors and a positive integer D ≡ 3 mod 4 coprime to a. Assume D>4a² and that there is a root b² ≡ −D mod 4a. Consider

    Q_b(X,Y) = aX² + bXY + cY²,     c=(D+b²)/(4a),     0<b<a.

These are positive integral forms of discriminant −D. The experiment selects prime D, but the argument also applies to composite D under the stated conditions. Complete the square:

    4a Q_b(X,Y) = (2aX+bY)² + D Y².

Each odd prime factor of a gives two possible signs for b. For even a, every odd square is 1 modulo 8 and there are two choices modulo 4 for b. For odd a, oddness is the only condition at 2. Thus there are 2^k solutions modulo 2a, by the Chinese remainder theorem. Replacing b by b+2a changes the basis by an integer shear. Reflection identifies opposite residues. Neither 0 nor a is allowed by coprimality. Exactly 2^(k−1) representatives lie in (0,a).

All the forms have only ±(1,0) as shortest vectors. For Y=±1, the minimum occurs at X=0 since b<a, giving c>a. For |Y|≥2 the lower bound D/a exceeds c. Hence c is the smallest norm away from the shortest line, and it increases strictly with b. These different c values rule out global integral isometries. Equivalently an integral basis change preserving the shortest line must relate b and B by B ≡ ±b mod 2a. This requires a single global sign.

For each prime ℓ, choose a sign e so eB−b is divisible by the ℓ-part of 2a. At odd ℓ dividing a the two roots differ only by sign. At ℓ=2 the two odd numbers agree up to sign modulo 4. At other places either sign works. Set t=(eB−b)/(2a). Its reduced denominator is invertible modulo every power of ℓ. Direct expansion gives

    Q_b(eX+tY,Y) = Q_B(X,Y).

The determinant is e. Reduce the same map at all powers of ℓ and combine prime by prime by the Chinese remainder theorem. This gives isometries at **every** modulus, compatible with reduction. The [checker](validate.py) also constructs maps on the composite modulus 9,081,072,000 for every pair. The finite example alone would not establish universality.

It follows that even an adaptive observer of all finite quadratic spaces up to local changes of basis, with their reductions and with a given minimum, cannot distinguish the representatives. This includes every histogram of Q modulo m. An observer with marked integer vectors across places or with a global alignment convention has more information. These local spaces are different data from the Euler factors of an individual Hecke eigenform. No violation of multiplicity one is asserted.

[FormalGen](kernel.json) checks three [Lean lemmas](Local.lean) for completing the square, the coefficient transport identity and the final integer sign restriction. The choice of local signs, Chinese remaindering, counting, spatial argument and analytic estimates are human-readable proofs outside that certificate.

## Which questions separate them?

At an odd prime p the number of zero vectors of Q modulo p, including the origin, is 1, 2p−1 or p according as −D is a nonsquare, a nonzero square or zero. Diagonalize using the completed square when p does not divide a. When it does, b is a unit and Q reduces to Y(bX+cY). The [reader](ask.py) uses these counts to constrain D in a declared finite range. This step has no general guarantee of uniqueness at the given list of primes. For example changing D by a multiple of four times the product of all observed odd primes preserves the signatures. Taking a further multiple of a keeps the admissible b. The range is essential.

For a cutoff L let N(L) count nonzero integer vectors of norm at most L. Then

    N(L) > 2 floor(√(L/a))    exactly when    L ≥ c.

This is invariant under relabeling vectors by any integral change of basis. Ask at the largest c in the lower half of the surviving list. Recurse in the half selected. Each reply is one bit. The exact worst-case count conditional on a,D is k−1, by the binary decision tree lower bound and the balanced construction above. Every branch in this family uses k−1 replies. An exact readout of c or a sufficiently precise real value is a different cost model. No lower bound on unrestricted acquisition follows.

## Why a single heat value works

Put δ=√D/2, H=δ/a, u=b/(2a), and Θ_b(t)=Σ exp(−πt Q_b/δ), including the origin. This is a unit-area lattice with shape u+iH. [Montgomery, Minimal theta functions, Lemma 4](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/5DBECC9443FE5D2E9722D50F9DB6FAE5/S0017089500007047a.pdf/minimal_theta_functions.pdf#page=6) already gives strict decrease in u for 0<u<1/2, H≥1/2, at any t>0. We use the following quantitative version at t=1 for H≥1.

Apply Poisson summation in X only, using the Gaussian transform. Write q=exp(−πH) and θ=πb/a. Then

    Θ_b(1)/√H = 1 + 4 Σ_{j≥1} q^(j²)
                    + 4 Σ_{m,n≥1} q^(m²+n²) cos(mnθ).

The two axes separately contain no b. The leading mixed term is 4q² cos θ. For any integer j≥1,

    |cos(jθ)−cos(jφ)| ≤ j² |cos θ−cos φ|,

by factoring the difference into two sines and using |sin(jx)|≤j|sin x|. The whole remainder relative to the leading difference is bounded by

    (Σ_{m≥1} m² q^(m²−1))² − 1 ≤ ((1+q³)/(1−q³)³)² − 1 < 0.01.

Here m²−1≥3(m−1) for m≥1 and q<0.1. So for b<B the gap is at least 3.96√H q² (cos(πb/a)−cos(πB/a)), in turn at least 7.92√H q² sin²(π/a), since the distinct odd representatives differ by at least two. The direction of the inequality and the exponential dependence on H both matter. At fixed a and increasing D no fixed nonzero absolute precision can suffice uniformly. The series also bounds the gap from above by a constant times √H exp(−2πH).

[Arb check](heat.py) compares the direct skew sum and the mixed expression with indices through 10 and tails below 10⁻⁴⁵. The skew rectangle contains the central canonical square of radius 10. For maximum coordinate r there are 8r sites and πQ/δ≥0.99r² in this cohort since Q≥a(X²+Y²)/2 and D<10a². Hence the omitted primal tail is bounded by Σ_{r≥11} 8r exp(−0.99r²) <10⁻⁴⁵. For the mixed sum replace 0.99 with π and allow the factor √H<2. Only the plotted axis values are truncated without a tail, and their independence follows algebraically.

## Infinite complex check

Use the area-normalized [Epstein zeta function](https://encyclopediaofmath.org/wiki/Epstein_zeta-function)

    E_b(s)=Σ_{v≠0} (Q_b(v)/δ)^(−s),    Λ_b(s)=π^(−s)Γ(s) E_b(s).

In two dimensions a determinant-one symmetric matrix has inverse given by conjugation by the integer quarter-turn. Poisson summation gives Θ_b(t)=Θ_b(1/t)/t. Mellin integration above and below T gives

    Λ_b(s)= T^(s−1)/(s−1) − T^s/s
            + Σ_{v≠0} [x^(−s) Γ(s,xT) + x^(s−1) Γ(1−s,x/T)],   x=πQ_b(v)/δ.

In particular Λ_b(s)=Λ_b(1−s) by taking T=1. This is a supplied mathematical mechanism. The learned discriminant sets the scale. The difference of the completed functions of a pair has the integral of the heat difference with positive real weights t^(s−1)+t^(−s) above 1. Thus it is strictly ordered at every real s, with the shared polar parts removed at 0 and 1. This deduction does not imply strict ordering off the real axis.

[Forecast](predict.py) uses T=1. [Grading](validate.py) at s=1/2+5i/4 uses the reflected argument, T=4/3 and a larger skew rectangle. Both calculations use Arb incomplete gamma and the same analytic law. On t≥3/4, both real powers in the integrand are bounded by 64 exp(5t) at the specified points. For x≥119 each upper integral is bounded by 64 exp(−0.75(x−5))/(x−5). Sum that bound twice over at most 61·41 discarded interior sites with x>120 and over 8r sites with x≥0.99r² for r≥11. The total is below the 10⁻²⁵ allowance. For s=6+2i the independent direct sum in the skew rectangle includes the canonical square of radius 32. Its remainder is at most Σ_{r>32} 8000 r^(−11) ≤ 800/32¹⁰. For shell counts to 4096 the canonical square has radius floor(√(8192/a)), enlarged to at least 10 in the predictor. The inverse of (X,Y)=(x+y,x+2y) has row sums in absolute value 3 and 2, which sets the skew enumeration lengths.

Carrier: software_orbit
Geometry: local isometries, incompatible choices of orientation and global theta shells
Tape-native loop: census modular zeros, derive candidate lattices, request cutoffs, predict prime shells and infinite Mellin values
Repro: bash replay.sh
Hardware dependency: none
