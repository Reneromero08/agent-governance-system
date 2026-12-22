# How a deleted Euler factor appears at the opposite cusp

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model

Research-Gate: diagnostic theory and counterexamples. No optimization or priority claim.

## Mathematical input

Use real normalized integral Hecke waves, with f(z)=Σ a(n) exp(2πinz), a(1)=1, weight k, parent reflection scale N and

    f(−1/(Nz)) = ε (−i√N z)^k f(z),   ε ∈ {−1,1}.

The [He and McKay table](https://link.springer.com/content/pdf/10.1007/JHEP01%282014%29113.pdf#page=7) supplies the integral-weight multiplicative eta products. The [eta transformation](https://dlmf.nist.gov/23.18) and pairing d ↔ N/d give ε=1 for the bases. Take the modular characters, [Hecke theory](https://math.mit.edu/classes/18.786/2024/LectureNotes15.pdf) and tempered coefficient bounds as mathematical inputs. Specifically assume multiplicativity across coprime indices, local denominator 1−a(p)X+χ(p)tX² at good p with t=p^(k−1), χ(p)=±1 and both reciprocal roots of modulus √t. At bad primes assume degree ≤1 with reciprocal root of modulus at most √t. Thus |a(n)|≤τ(n)n^((k−1)/2)≤2n^(k/2). Real trace and χ=−1 force zero trace. These inputs include the weight-one cases. The experiments do not certify the classification or prove temperance.

For squarefree odd m prime to N, translate by a/m with weights proportional to ψ(a), ψ the primitive quadratic character mod m. The resulting Fourier multiplier is ψ(n) after normalization by the Gauss sum. For units a choose b ≡ −1/(aN) mod m. The matrix with rows ((1+aNb)/m, a) and (Nb,m) has determinant one and carries −1/(N(z+b/m)) to a/m−1/(Nm²z). Thus the transformed sum has scale Nm² and multiplier ε χ(m) ψ(−N) after extracting (−i√(Nm²) z)^k. Here χ(m) is the Jacobi symbol of (−1)^k times the product of the base eta arguments modulo m. Twisting preserves good determinants away from m. This proves the stated reflection scale, without a minimal conductor inference.

## Reversing a deletion

Write V_d f(z)=f(dz). Removing every multiple of a squarefree product P of good primes from f gives

    D = ∏_{p|P} (1−a(p)V_p+χ(p)t V_{p²}) f.

This follows by formal multiplication of each local series by its denominator. At scale L=NP² the term V_d goes to ε(P/d)^k V_{P²/d} after removing the weight multiplier. Hence the leading coefficient at the other end is C=εχ(P)/P. After dividing by C each local operator is

    1−χ(p)p a(p)V_p+χ(p)p² t V_{p²}.

For negative χ the trace vanishes. In either case the new polynomial is precisely A(pX) for A(X)=1−a(p)X+χ(p)tX². The dual coefficients b obey |b(n)|≤2n¹⁴. In fact after factoring out 2n^(k/2), each relevant p costs at most 1+2√p+p≤p³. Inverting this filter is triangular. The first two entries are

    b(p)   = (1−χ(p)p) a(p)
    b(p²)  = a(p)b(p)+χ(p)(p²−1)t.

When the prime is known, a nonzero b(p) forces positive determinant and fixes the trace. Otherwise the sign of b(p²) fixes the determinant. All erasures in the panel have p²≤49.

## The local depth needed if amplitude is missing

Normalize u=b(p)/√t, v=b(p²)/t, w=b(p³)/t^(3/2). An intact local series under the stated assumptions has u²≤4, u²−v in {0,±1} and w=2uv−u³. A deleted negative determinant gives u=0, v=1−p². For positive determinant put x=a(p)/√t. Then

    u=(1−p)x,   v=xu+p²−1,   w=xv−u.

For p≥3 and u²≤4 this forces v≥p²−1−4/(p−1)≥6. At 2 the square test can survive only for 2x²−3 in {0,±1}. In that case x² is 1, 3/2 or 2. The cubic residual

    w−2uv+u³ = p(p−1)x(2p+1−p x²)

cannot vanish there. The level-11 erasure and its intact twist by 5 really agree at 2 and 4 and differ at 8. The third power is necessary in this restricted local experiment, where global metadata are excluded. [Lean](Local.lean) checks a scaled square identity, this polynomial residual and its x²=2 specialization. No analytic statement is delegated to Lean.

## Why the degree assumption matters

For the local example, the reciprocal of

    (1−2X+2X²)(1+4X³+8X⁶)²

begins 1+2X+2X²−8X³. Every reciprocal root has modulus √2. This is a valid degree-14 local alternative through index 8.

More generally take *any* finite integral multiplicative prefix normalized at one and integer k≥1. At each observed prime, start with its observed truncated series S. Successively kill the coefficient of X^j in S times the accumulated denominator. To cancel an integer c at that position multiply by |c| copies of

    1−sign(c)X^j+t^j X^(2j).

No earlier coefficient changes. The two roots in X^j have modulus t^(−j/2), so every reciprocal root in X has modulus √t. Larger integral middle coefficients up to 2t^(j/2) speed up the construction. Pad by 1+t^m X^(2m) beyond the observed exponent to a common even degree across all primes and records. Unseen primes can take (1+tX²)^(degree/2). This defines convergent Euler products for Re(s)>(k+1)/2 by absolute summability. One may change any unseen prime to get infinitely many extensions. The example degree 102 is sufficient, with no minimality claim. No analytic continuation, conductor, matching spatial samples or automorphic realization follows. This is a counterexample for finite local coefficients alone.

## Two views give a different invariant

Let H, B denote the normalized direct and reciprocal series at a prime. In our scalar model an untouched prime has H=B=F. An erased one has H=1 and B=A(pX)/A(X)=F(X)/F(pX). Therefore, with R=B/H, solve

    E(X) = R(X) E(pX),   E(0)=1.
    (1−p^j)e_j = Σ_{i=1}^j r_i p^(j−i) e_{j−i}.

For every j≥1 the diagonal is invertible. The parent local series is H E, regardless of how late the first nonzero coefficient appears. In logarithmic coordinates the coefficient at j of log R is (1−p^j) times that of log E. Equivalently E(X)=∏_{l≥1} R(X/p^l)^(−1) near zero. The visible defect measures the missing local series through the same depth.

This inversion works formally for any degree **if** these two-view identities hold. The holomorphic scalar experiment supplies the identities for its degree-two deletions. No claim about the archimedean transform for arbitrary degree follows. If the first deviation is beyond the prefix, its absence here proves nothing about later coefficients. A rival with a free unrelated dual wave could absorb any discrepancy. The common reflection law is essential.

Carrier: software_orbit
Geometry: low cusp decay, normalized leading amplitude and reversed Euler factors
Tape-native loop: read three points, choose a complex arc, restore local data, predict the parent, check by direct spatial integration
Repro: bash replay.sh
Hardware dependency: none
