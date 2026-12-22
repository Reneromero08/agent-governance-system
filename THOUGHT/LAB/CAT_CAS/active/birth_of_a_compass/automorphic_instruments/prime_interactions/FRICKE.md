# What reflection buys the observer

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error fricke.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compute the joint kernel on full cusp spaces
OFF-FRAME: trivial character, known level and Fricke sign, even positive weight, exact coefficients

Research-Gate: diagnostic mathematical proof with a retrospective rank check. No optimization.

Two recordings each omit a different prime's multiples. Together they omit exactly the multiples of the product. Can the omitted wave still satisfy the same global symmetry as the observed one? Here is an exact answer on a **whole space**, without decomposing the signal into eigenforms.

## Joint kernel

Let k be positive and even, with trivial character, level N and fixed Fricke sign ε. Use W_N f(z) = N^(−k/2) z^(−k) f(−1/(Nz)). This convention and normalization of Γ₀(N) are described in [Cohen's notes](https://math.uni.lu/nt/summerschool2018/Cohen-MF-notes.pdf#page=47). In each of several separate tapes observe every Fourier coefficient aₙ with p ∤ n, for a different prime p. Write D for their product. The kernel on S_k(Γ₀(N))^ε is

    0                                         if D² does not divide N
    {g(Dz) : g ∈ S_k(Γ₀(N/D²))^ε}            otherwise.

The divisibility condition enables a loss. Its dimension is exactly that of the lower sign space, which can itself be zero. Here level means an ambient transformation law. The statement does not assume primitive conductor N. The sign of W_N and the root number can differ by i^k. We use exact agreement of the signs in the specified convention.

## Proof

A difference h in the kernel has period 1/D. Thus g(z)=h(z/D) has period 1 and, by direct substitution, W_M g=εg with M=N/D², initially a positive rational. Its weight-k stabilizer contains T=[[1,1],[0,1]], the conjugate of Γ₀(N) by z↦Dz and, by reflecting T or its inverse, U=[[1,0],[M,1]].

**Why M must be integral when h is nonzero.** The stabilizer in PSL₂(R) is discrete. Otherwise choose distinct lifts approaching the identity and divide their differences from the identity by their norms. A subsequence has a nonzero limit [[a,b],[c,−a]] by determinant one. Differentiating the weight-k equation along that subsequence gives

    (b + 2az − cz²) g′(z) + k(a − cz) g(z) = 0.

Replace z by z+m for every integer m. Periodicity of g and g′ makes this a polynomial in m. The quadratic, linear and constant coefficients successively force c=a=b=0 since a nonzero cusp form is nonconstant. This is impossible.

The conjugate congruence subgroup has finite hyperbolic area, hence finite index in this discrete overgroup (infinitely many disjoint copies of a small open disk of positive area would otherwise fit in that quotient). Some positive power of TU must therefore lie in the conjugate subgroup and have integral trace up to sign. But trace(TU)=2+M. Traces of positive powers are monic integer polynomials in that trace by the determinant-one recursion. A rational input giving an integer is integral by the rational root theorem. Thus D² divides N.

**Why the lower level is exactly sufficient.** Now M is an integer. The conjugate subgroup already supplies the matrices of Γ₀(M) whose upper-right entry is divisible by D and lower-left entry by MD. For γ=[[a,b],[Mc,d]] in Γ₀(M), left multiply by T^r to make the upper-left entry a unit mod D. For each prime dividing D there is at most one forbidden residue for r when Mc is nonzero modulo that prime. Otherwise a is already a unit there. Combine choices by CRT. Left multiply by U^s to make the lower-left entry a multiple of MD. Right multiply by T^t to make the upper-right entry a multiple of D. The new matrix belongs to the supplied subgroup. Undo these steps to obtain γ in the stabilizer. Cuspidality persists because rational scaling takes rational cusps to rational cusps and rescales their local periods by positive rational factors. This proves the inclusion.

Conversely conjugating Γ₀(N) by z↦Dz gives a subgroup of Γ₀(M), and substitution transports the sign back unchanged. Every g(Dz) has all of its Fourier support on D-multiples. This proves equality. The argument works for an arbitrary integral dilation D if the joint missing set is exactly its multiples.

## Finite witnesses for an infinite statement

For each p, the visible series is

    h(z) − (1/p) Σ_{j mod p} h(z+j/p).

It is cuspidal at level Np². Indeed for γ=[[a,b],[c,d]] in Γ₀(Np²), the matrices T^(j/p) γ T^(−l/p) lie in Γ₀(N) on choosing l≡jd/a mod p, a permutation of the residues. The upper-right entry is b+(jd−la)/p−jlc/p². Rational translations preserve vanishing at cusps. By the [valence bound](https://warwick.ac.uk/fac/sci/maths/people/staff/visser/modular_forms_honours_project.pdf#page=50), checking each visible series through floor(k [SL₂(Z):Γ₀(Np²)]/12) suffices. This is a conservative sufficient bound. Once restricted to the kernel, measuring a_{Dn} through the analogous lower-level bound for n determines the entire residual g. Exact Fourier access is essential here. This does not bound the precision required to invert noisy gas measurements.

## An independent full-space check

Take k=12, D=6, signs ±. The [rank script](fricke.py) uses no fitted wave data or theorem-based rank prediction to select columns. It enumerates nonnegative eta products of total exponent 24 with at most five distinct arguments dividing N. Both weighted sums Σ d r_d and Σ (N/d) r_d must vanish mod 24 and Π d^r_d must be square. These give trivial character by the [eta quotient criterion](https://educ.jmu.edu/~webbjj/papers/onspacesetaQ.pdf#page=2). All cusp orders are positive. The eta transformation sends these products to their reversed arguments N/d with factor N⁶/√(Π d^r_d). Form both signed projections and take independent integer columns. From the [dimension formula](https://www.wstein.org/books/modform/modform/dimension_formulas.html), with index I=2N and no elliptic terms the dimension is 11I/12 minus half the cusp count. The columns reach that dimension in every case. This checks completeness independently of the kernel formula.

Ranks below use only indices n≤2N with 6 ∤ n. Each entry gives visible rank / space dimension. The actual generating exponents are in [spaces.json](spaces.json).

| N | Without sign | Positive | Negative |
|---:|---:|---:|---:|
| 6 | 8/9 | 5/5 | 4/4 |
| 12 | 17/19 | 10/10 | 9/9 |
| 18 | 26/29 | 15/15 | 14/14 |
| 36 | 51/60 | 30/31 | 29/29 |

The hidden direction at 36 is Δ(6z)=η(6z)^24. Its first coefficient at index 6 is one. Adding precisely that row gives positive rank 31. No number of further readings of either entire deleted series can recover it. Even a normalized pair of rivals is available. Take Δ(z)+36⁶Δ(36z), then add Δ(6z). Both have first coefficient one, positive Fricke sign and identical visible series. At that level a *third deletion* at prime 5 would also expose index 6. The combined ranks concern the whole linear space before fixing a sign, not the nonlinear union of the two eigenspaces.

The proof is mathematical, with exact integer checks at four levels. It has not been mechanized in Lean or independently refereed. This is a consequence of classical modular constraints. No historical priority claim or extension to Picard waves is assumed.

Carrier: software_orbit
Geometry: intersections of prime erasures with an eigenspace of reflection
Tape-native loop: predict the joint kernel from the level, rank the visible Fourier data, challenge with a missing coefficient
Repro: bash replay.sh
Hardware dependency: none
