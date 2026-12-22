# The conductor is a drift, the erasure is a periodic signal

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar

Research-Gate: diagnostic post-test mathematical argument. No optimization.

The [class-character work](../blind_classes/RIGIDITY.md) explained why two scalar reflections of a common masked series can have different scales. Here the clean primitive form has scalar reflection and the masked series usually does **not**. What remains measurable is the failure of scalar reflection itself.

## Recovering the arithmetic from direction

Assume a real normalized holomorphic primitive form of positive even weight k and trivial character with sign ε, conductor N. Delete a finite set E of good primes. The local roots α,β have sum aₚ, product p^(k−1) and modulus p^((k−1)/2). On s=k/2+it put

    Pₚ(t) = (1−α p^(−s))(1−β p^(−s)),    P(t) = ∏ Pₚ(t).
    D(t) = L(s) P(t),    Z(t) = Γ(s) (2π)^(−it) D(t).
    S(t) = Z(t)/conjugate(Z(t)).

This ratio is the phase doubled. A sign flip of a real critical value disappears. The primitive functional equation gives

    S(t) = ε exp(−it log N) P(t)/conjugate(P(t)).

At an isolated zero of L the right side defines the continuation of S. Finite observations at a zero do not give a direction. Each deleted linear factor stays inside the disk of radius 1/√p about 1. Its log consequently has a bounded continuous branch with zero winding. Differentiating the absolutely convergent power series gives

    S′(t)/(i S(t)) = −log N
        + 2 Σ(p in E) log p Σ(j≥1)
          (αʲ+βʲ) p^(−jk/2) cos(jt log p).

The mean is −log N. Each nonzero frequency says which prime power was removed. Indeed j log p = l log q forces pʲ=qˡ. Multiplying by the matching exponential and averaging isolates each coefficient by absolute convergence. For a known weight the first harmonic determines aₚ. When aₚ=0 the second has coefficient proportional to −2/p and survives. Recover the sign by dividing out the reconstructed terms. Thus **the entire omitted good-prime set is identifiable even when some first harmonics vanish**. This is an exact statement about a function. Derivative estimation from noisy phase samples has no uniform guarantee here.

There is a boundary to this argument. If an arbitrary local multiplier replaces a good-prime deletion, its factors may wind or have critical zeros. For example 1+p p^(−s) in weight two has phase ratio exp(−it log p) off its zeros. It looks exactly like a change of scale. A modulus assumption on the factors is substantive. It is also essential to know whether the wave was primitive before masking.

## Finite direction theorem

Assume the candidate list consists of the above families with at most m deleted primes, N(∏ p)² ≤ B, and even weights in a range of half-width difference d=(k_max−k_min)/2. At equally spaced t=t₀+jΔ assume phase is available on **2 × 9ᵐ × (d+1)** consecutive samples with 2Δ log B < 2π. Then equality of directions forces the same weight, conductor, deleted primes, traces and sign. It need not force the same primitive eigenform.

Proof. Compare candidates 1 and 2 for the **same observed phase of D**, with the centered t coordinate fixed. Multiply out their predicted ratios. Cancel the shared gamma factors using Γ(z+1)=zΓ(z). If weight 1 is larger, this leaves a rising factorial R(it) starting at k₂/2 and of degree (k₁−k₂)/2. The difference is

    ε₁ N₁^(−it) P₁ conjugate(P₂) R(−it)
      − ε₂ N₂^(−it) P₂ conjugate(P₁) R(it).

Each product has at most 9ᵐ frequencies, all in [−log B,log B]. Group repetitions. Sampling yields a sum of polynomials in j, degree ≤d, times distinct nonzero exponentials λʲ. The step bound prevents different frequencies sharing a sampled node. The product of shift factors (shift−λ)^(d+1) annihilates the sum. Its order is at most the displayed count and its constant coefficient is nonzero. A zero block of that length forces the entire sequence to vanish. Applying all factors except those of one node isolates a single polynomial on which the other factors are invertible by triangularity. Hence its coefficients vanish. This restores the continuous identity as well.

For unequal weights the coefficients at a common nonzero term would require R(it) proportional to R(−it). Their nonempty sets of roots lie in opposite half-planes. At least one term exists since each local product is nonzero at t=0. Therefore the weights agree. Now apply the drift and harmonic argument. This proof does not require a prime conductor or integer trace. It does require the scale and degree bounds.

For one missing prime and B=1600 take Δ=1/4. **18** exact directions suffice at known weight and **108** suffice for weights 2,4,...,12. These are upper bounds. The two nonuniform readings in [the transfer](REPORT.md) used a finite integer grammar with explicit elimination and do not instantiate this uniform theorem. A claim of universal two-point recovery would exceed the evidence.

## What even perfect direction data cannot recover

Let f be the primitive weight-two form at level N with f(z)=Σ aₙ exp(2πinz), a₁=1. Put

    F(z)=Σ(j=0..e) bⱼ f(pʲz),    P(X)=Σ bⱼ Xʲ,    b₀=1, bₑ≠0.

This P denotes the **source**, not the deletion polynomial. By dilation F is a cusp form for Γ₀(Npᵉ). Indeed conjugation by the dilation clears the lower-left entry by pʲ and multiplies the upper-right entry by pʲ. Rational cusps map to rational cusps with positive rescaling in local coordinates, so decay is preserved. Its level is exactly M=Npᵉ. Under z↦−1/z with weight factor z⁻², the j-th term is a nonzero constant times f(z/(Npʲ)) by primitive Fricke symmetry. The lowest frequency at that cusp is 1/M, coming only from the top term. Any possible level L gives period L there by conjugating translation by L. Hence M divides L.

All Fourier coefficients away from p agree with f. Removing every p multiple makes even the full complex L-functions identical by analytic continuation. In contrast, write Λ_M(F,s)=(√M/(2π))^s Γ(s) L(F,s). Direct substitution into the primitive reflection gives

    Λ_M(F,s) = ε Λ_M(G,2−s),      G has polynomial Q,
    Q(X) = pᵉ Xᵉ P(1/(p²X)).

Q reverses twice to P. Scalar reflection requires Q proportional to P. Reflection to the conjugate requires Q proportional to the coefficientwise conjugate of P. In either case |bₑ|=pᵉ is necessary. Indeed Q₀=bₑ/pᵉ and Qₑ=pᵉ. For degree two the reversal is (1,u,v) ↦ (v/p²,u,p²). The depleted polynomial (1,−aₚ,p) fails. This was the [source error](CORRECTION.md). A real polynomial (1,u,p²) passes for every real u. Hence even fixing the sign, level and complete depleted wave still leaves an infinite line of indistinguishable sources. The weight-two stabilizations have |b₁|=√p and also fail both proportionality tests at level Np. This concerns the specific vector. The primitive representation retains its own functional equation.

Finally fix f,p and allow arbitrary complex b₁,b₂. One complex linear spatial sample has a nontrivial null direction. For two rows the determinant of the columns f(pz),f(p²z) decides uniqueness exactly. Two suitable points exist because these functions have distinct leading exponents. This is a two-reading minimum for unrestricted complex coefficients in this linear observation model. It is **not** a lower bound on the finite panel after imposing a discrete prior. [Lean](Phase.lean) checks the cleared quadratic reversal, a null direction and elimination. The other arguments above are not formalized.

Carrier: software_orbit
Geometry: reflection of a local polynomial and oldform dilation
Tape-native loop: read depleted gas, propose spatial probes, open two responses, predict both Mellin values
Repro: bash replay.sh
Hardware dependency: none
