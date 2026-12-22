# From a shell to a spectrum and back

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two

Research-Gate: diagnostic prime transfer and verification. No optimization.

## Data flow

The source lattice is P/√p from [LAW](LAW.md). At p=2 one has z=(4x+y+i√D y)/√8. At p=13 the generator uses (26x−9y+i√4027 y)/√52. Both sources sum the exact integer real part of the numerator power on a requested shell, keeping one point modulo sign. The only data sent initially are rounded integers in millionths. The roster and general arithmetic assumptions are public to the author. Code guards restrict each reader to its declared bank, with output comparisons during replay. They are data-flow checks in the local process. The SHA manifests provide integrity, without external timestamps.

1. [Read](read.py) infers h,H,D from [six dyadic positions](observed6.json), then [the requested additions](observed10.json). The two zero-return rows triggered two new samples at r=8 and one at r=10. [The transfer](odd_read.py) uses the two real samples at the disclosed base 13. No probe at another prime goes into either forecast. The arithmetic decoder later generates other primes from its model.
2. [Predict](predict.py) evaluates the ideal extensions using the cyclic subgroup and, where necessary, a complementary generator. It multiplies the local Euler coefficients through 640 (2048 on the transfer). It writes [the original predictions](forecast.json) and [the second panel](odd_forecast.json), pinned separately by answers.sha256 and odd_prediction.sha256. No numerical root data from verification enter either forecast.
3. [Principal lattice verifier](trace.py) has no prime predictions or nonprincipal sample tape. Its only source parameters in the original test are the field and exponent needed to enumerate principal lattice vectors. It tests basis primes 2 then 3 after the predictions were committed. [The second verifier](odd_trace.py) knows 13 and 17 from the design. It tries the sum only after testing the separate actions. Its prime code 0 denotes the sum.
4. [Grade](grade.py) and [transfer grade](odd_grade.py) match the independently sorted eigenvectors by the base prime and any additional requested prime. Each matching coefficient is counted separately from genuine predictions. The two complex evaluations are held out for every eigenvector. Conditional on the published arithmetic promise the input determines a set of waves. There is no hidden choice of one privileged wave in each set.
5. The [rejoining audit](rejoin.py) is retrospective. The real moment identity is the real part of the complex formula. The test computes the latter on the identified canonical lattice, comparing 768 terms in each of eight fields with direct shell sums. Complex orientation uses the generator of the chosen P above 2. Conjugating that choice preserves all the real data and gives disjoint complex enclosures in 859 positions. A sign at the first even return distinguishes the two choices because its imaginary part is nonzero. Recovery of absolute orientation from real data is excluded.

## Independent exact operators

Write E for the uniform average over all extensions and g(n)=E λ(n). Character orthogonality gives

    g(n) = Σ Re(z^(2h)) / n^h,

summing z in the full ring of norm n modulo ±1. Enumerating x²+D y²=4n with x,y of the same parity computes this scalar in rational arithmetic. It requires no ideal generator, fitted angular weight or eigenvalue. The independent reconstruction uses the local multiplication identity, which follows by induction from the Euler recurrence and prime factorization,

    E[λ(a) λ(b)] = Σ_{l|gcd(a,b)} ε(l) g(ab/l²).

Greedily retain independent indices m_i through exact Gram ranks in a rectangular grid of powers of the two specified primes. The resulting rank equals the number of reduced forms in every case. This upper bound matters. A stationary rank in an arbitrary subspace would not prove completeness. Let G be the Gram matrix and A_r have entries E[λ(m_i) λ(r) λ(m_j)] computed by the recurrence. In this basis T_r=G⁻¹ A_r is multiplication by λ(r). The column for λ(n) is G⁻¹ times the mixed moments against all the basis indices.

Choose a cyclic multiplication matrix B and let K have columns 1,B1,…,B^(g−1)1 where 1 denotes the constant function. Exact invertibility means all coefficient functions are polynomials in B. Express λ(n) in this basis, then evaluate its polynomial at each root of the characteristic polynomial. An interval root finder proposes disjoint intervals and exact rational signs certify one real root in each, exhausting the degree. For every prime through 97 the verifier also checks G times the matrix polynomial against A_r entry by entry over the rationals. No angular prediction is used to align the roots until the final scoring stage.

## Infinite transfer

For each ideal class choose an integral ideal J in the inverse class. The contribution of the class to the normalized spatial wave is χ(J)⁻¹ times the angular sum on the lattice J/√N(J), modulo sign. All these lattices have area √D/2. The [planar Fourier argument](../vector_mirror/SOURCE.md) without the residue cut gives the following identities. In the formula let H₀=2π/√D, X_n=H₀ n.

    F(Y)=√Y Σ λ(n)(X_n Y)^h exp(−X_n Y) = F(1/Y),
    Λ(s)=H₀^(−s) Γ(s+h)L(s) = ∫ F(exp u) exp((s−1/2)u) du.

The integral runs over the real line. Both ends have exponential decay in Y or its inverse. Thus Λ is entire and Λ(s)=Λ(1−s). The scale, shift and sign follow from a supplied family theorem. The later numerical check cannot replace that argument.

**Prediction.** Split the integral at Y=1 and use reflection. For each n the completed contribution equals λ(n) times

    X_n^(−s) Γ(s+h,X_n) + X_n^(s−1) Γ(1−s+h,X_n).

For the first omitted n let X=H₀n, ρ=(1+1/n)^(h+1) exp(−H₀) and B=n X^h exp(−X)/(1−ρ). Since log Y≤Y−1 on Y≥1, each integral tail costs at most B/(X−h−3). Reflection predicts the spatial value at 1/2 by summing at 2 with error ≤2^(h+1) B.

**Independent check.** [Quadrature](unfold.py) uses the exact matrix reconstruction through 768 terms or 2048 on the larger discriminant. It directly compares Y=1/2 and 2 before folding the integral about zero. It pairs a log mesh of spacing 1/24 through 6 or 7. Both calculation routes share the reflection theorem and the interval library. This is a test of coefficients and analytic evaluation under that theorem. It is not a blind derivation of the functional equation.

For completeness, in the strip |Im u|≤1 put Y=exp(|Re u|), and take lower bounds a=0.28 or 0.098 for H₀ and b=0.15 or 0.052 for H₀ cos(1). After reflection, each summand on either half is bounded by exp(2) n (H₀ n)^h Y^(h+3) exp(−bnY). Integrating in d log Y, using h≤3 and Σ n⁻²<2, gives an edge bound 4 exp(2)·120/(b⁶ a²). [Theorem 5.1 on the real-line trapezoid rule](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf) gives twice this divided by exp(48π)−1. On the real line the omitted mesh tail at Y=exp(6) or exp(7) costs at most 8 Y³(aY)^h exp(−aY), bounding the two geometric ratios in n and mesh position by 1/2. Use h=3 on the first panel and h=1 on the transfer.

At first omitted shell n the retained mesh tail is bounded by n(an)^h exp(−an) times the total mesh mass and a geometric factor 10 or 24. The envelope decreases for Y≥1. At Y=1/2 use n(an/2)^h exp(−an/2) with the same geometric factor. The programs check these inequalities at runtime, giving 10⁻²⁹ in completed integral units and 10⁻³⁴ in spatial units before conversion and storage. Absolute errors include serialization and interval arithmetic.

## Reproduction and failures

Run **bash replay.sh** with the Lab Python environment, python-flint 0.9, Pillow, DejaVu Sans, Lean and FormalGen. The run uses one numerical thread at reduced priority. The first refactor to support odd base primes caught a tuple versus JSON list mismatch and a local matrix variable shadowing the base prime. The generalized code replays the original pinned data and predictions without changes. The earlier code digests are retained in the original pin files. A broad Lean tactic hit its instantiation limit and a list proof used the wrong premise. Explicit induction steps passed with the same statement lock. [Kernel record](kernel.json). The verified lemmas cover a discriminant identity, a local twist identity and isolation of a nonregular summand under supplied closure assumptions. The ideal-class, valuation, integral and numerical arguments are outside the kernel check.

Carrier: software_orbit
Geometry: first return of a split ideal and multiplicity of the invisible ideal classes
Tape-native loop: read powers of two, infer the discriminant, predict missing prime actions, test from principal shell sums
Repro: bash replay.sh
Hardware dependency: none
