# How an infinite ambiguity collapses to finitely many phases

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision

Research-Gate: diagnostic mathematical argument after the frozen test. No optimization.

Suppose two meromorphic functions F and G really obey a polynomial shift relation for their return ratio R(s)=G(b−s)/F(s). The two are allowed different channels. The emerging law has three parts. An arithmetic scale and a set of roots determine how the ratio changes along a lattice. A periodic function supplies what the lattice steps cannot observe. A growth bound limits which periodic functions are possible.

## Conditional finite determination

Assume R(s+h)=P(s)R(s) as a **meromorphic identity**, with h positive and P of degree 2d, leading coefficient a real of sign (−1)ᵈ. Require R holomorphic and polynomially bounded in |Im s| on at least one closed strip of width h far enough right. For normalized absolutely convergent Dirichlet F this follows when G is holomorphic and polynomially bounded on the corresponding left strip, since F is bounded away from zero sufficiently far right. Multiplicity of roots is allowed in the proof.

Write θ=0 for a positive, θ=π otherwise, and take the roots ρ of P with multiplicity. Define

    B(s) = exp[(log(|a|h^(2d))+iθ)s/h] ∏ Γ((s−ρ)/h).

By the [gamma recurrence](https://dlmf.nist.gov/5.5#E1), B(s+h)/B(s)=P(s). Thus U=R/B has period h. Since 1/Γ is entire and R is regular in the far strip, periodicity makes U entire. Uniform [vertical Stirling asymptotics](https://dlmf.nist.gov/5.11#E9) on that strip give

    |U(x+it)| ≤ C(1+|t|)^A exp[(πd |t| + θ t)/h].

The j-th Fourier coefficient is the integral average of U(s) exp(−2πijs/h) along any horizontal period. Moving the contour up or down makes this integral tend to zero outside the integer band

    −(d+θ/π)/2 ≤ j ≤ (d−θ/π)/2.

The sides of the rectangle cancel by periodicity. The band contains exactly d+1 consecutive integers. The Laurent series under w=exp(2πis/h) therefore terminates. At any d+1 points with distinct w, the coefficients are uniquely determined by Vandermonde interpolation. With d or fewer there is a nonzero Laurent polynomial in this band vanishing there. This last lower bound is in the periodic interpolation family and makes no assertion that every interpolation corresponds to automorphic forms.

This explains the measured 2, 3 and 4 terms. The proof upgrades an empirical Fourier cut to a necessary one given vertical growth and a global shift law. Without the latter hypothesis, the [counterexample](FORK.md) breaks the upgrade. The [Picard completion argument](../picard_completion/LAW.md) constrained a one-sided spatial transform to a constant multiplier. A reflected ratio has gamma factors on both sides and can retain several harmonics.

## Why parity goes missing

For a primitive Dirichlet character χ with conductor q, parity e in {0,1}, write z=s+δ+iτ and δ=(1−b)/2. The paired channel uses the conjugate character and the opposite imaginary translation. At b−s its native argument is 1−z. In standard [Dirichlet functional equation conventions](https://dlmf.nist.gov/25.15#i),

    R(s)= ε⁻¹ (q/π)^(z−1/2) Γ((z+e)/2) / Γ((1−z+e)/2)
    ε = Σ χ(n) exp(2πin/q) / (iᵉ √q)       over n=1,...,q.

The shifts by two give

    R(s+2)/R(s) = −(q/(2π))² (z+e)(z+1−e)
                 = −(q/(2π))² z(z+1).

Even perfect measurements of this polynomial miss e. Products multiply the polynomials, so the leading coefficient for d characters determines the product of conductors (2π)ᵈ √|a|. It need not tell which conductor belongs to which twist. The roots come in pairs separated by one. A different partner channel with the right polynomial is not authenticated by its roots alone.

The [Euler reflection formula](https://dlmf.nist.gov/5.5#E3) replaces the reciprocal gamma by a gamma times cos(πz/2) for even parity or sin(πz/2) for odd parity, up to a constant. After the gamma interpolation above and clearing monomials, each factor contributes a single root in the coordinate v=exp(−πis),

    v = (−1)^(1−e) exp(iπδ) exp(−πτ).

Thus the *direction* of a periodic root, after correcting the inferred center, identifies parity. Its *radius* recovers the imaginary translation a second way. For the two channels at conductor 11 the roots are ±exp(−π/3). The learner received neither this expression nor the conductors when making predictions. [Interpretation](interpret.py) uses these formulas after the forecasts.

## A different gamma family on the same interface

For a level-one holomorphic cusp form of weight k write u=s+(k−b)/2. By the [holomorphic functional equation](https://www.pdmi.ras.ru/~lowdimma/BSD/Milne-Ell_curves-2006.pdf#page=205),

    R(s) = (−1)^(k/2) (2π)^(k−2u) Γ(u)/Γ(k−u)
    R(s+1)/R(s) = u(k−u−1)/(2π)².

The one-step polynomial has roots k−1 apart. Its two-step composition is also legal. Recovering both is compatible with a single return law. For these examples the smallest tested step is one. The learner detects this distinction from values. Calling the templates Dirichlet or holomorphic, recovering k and applying the conductor formula are subsequent interpretation inside known families.

## What the theorem licenses

For the frozen positive sources the displayed identities supply global witnesses and vertical polynomial growth follows directly on a far-right strip by the gamma quotients. The measured recurrence and periodic coordinates match them to finite precision. The exact formulas and interpolation argument supply the analytic reasoning. The data alone cannot rule out unrelated polynomial shifts, periods outside the menu, higher-degree fits or changes of the underlying space. No inference of a unique Euler product from a phase law follows.

Carrier: software_orbit
Geometry: recurrence on reflected ratios and its periodic ambiguity
Tape-native loop: shuffle banks, infer law, seal forecasts, compare new values and independent phase factors
Repro: bash replay.sh
Hardware dependency: none
