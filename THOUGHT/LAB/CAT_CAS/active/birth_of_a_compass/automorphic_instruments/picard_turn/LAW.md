# A vertical phase law from the first unequal prime traces

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise

Research-Gate: diagnostic sufficient condition, including failed transfers. No optimization.

## Remove the common factor

Fix one normalized eigenbranch. Write w=σ+iT in the length convention, so an ideal of norm q has weight q^(−w/2). Denote by G_h the full gas twisted by exp(−ih arg m), h a multiple of four. Opposite twists have identical radial Mellin factors at the same argument. Thus their quotient also equals a quotient of completed waves wherever that is defined. On σ≥4.5 both Euler series are absolutely convergent. Use the Euler logarithm

    Z(w) = log G_h(w) − log G_{−h}(w).

The velocity below is the rate of change of **arg Z**, not arg G or arg of the quotient. The quotient is exp Z and stays near 1 in the successful cases. A common nonzero complex rescaling at each argument cancels in the ratio. Hand exchange negates Z and preserves velocity.

Inert factors and the ramified prime cancel. For a split norm q put z=exp(−ih arg p), where p is its representative in the open first octant. The prime and its conjugate have real traces c and d. With x=q^(−w/2) the difference between the reverse and forward local denominators is exactly (c−d)(z−1/z)x(1−x²). For the log, define P₀=2, P₁=c, Pₖ₊₁=cPₖ−Pₖ₋₁. Expanding the two reciprocal roots gives

    Z = Σ_{q split} Σ_{k≥1} (Pₖ(c)−Pₖ(d))(zᵏ−z⁻ᵏ) q^(−kw/2)/k.

This proves the null controls h=0 and c=d everywhere. It also explains why knowing the first split prime alone is insufficient. Its coefficient contains both a trace difference and an angular sine. Either can be tiny.

## The certificate

On σ₀=4.5 write the term q=5,k=1 as i a exp(−iωT), ω=log(5)/2. Put A=|a|. For every other term j let bⱼ majorize its magnitude on that line, νⱼ=k log(q)/2>ω. Write b and d for the actual absolute mass and its frequency-weighted sum. Use independent upper bounds B≥b and D≥d. Uniform convergence with derivatives follows from the bounds below.

* If B<A, demodulating by the leading term leaves a disk about 1 of radius B/A. The phase error is at most arcsin(B/A) by the tangent from zero. Z cannot vanish. In these cases A+B<π, so Z is also the principal log of the ratio and the two gases cannot agree.
* If D<ωA as well, |Z′(w)+ωZ(w)|≤d−ωb, where the prime denotes the complex derivative. Hence |Z′/Z+ω|≤(d−ωb)/(A−b)=ω−(ωA−d)/(A−b)≤D/A<ω. The same bounds hold farther right after dividing the individual magnitudes by exp(−ω(σ−σ₀)). Every relative remainder decreases. The lower bound for |Z| itself scales down by this same exponential.
* Consequently d arg Z/dT = Re(Z′/Z) < 0. So does ∂ log|Z|/∂σ. Integrating the bounded phase error over endpoint differences gives limiting mean angular velocity −ω. More precisely, the net change over length L differs from −ωL by at most twice the angular error, independently of the initial height.

**Global consequence.** With both margins positive, a continuous analytic choice of −log Z exists on the half-plane. Take the log of the demodulated disk and restore the linear term. The derivative has strictly positive real part. Along the segment between any two points the divided difference is the average of this derivative. It cannot be zero. Thus log magnitude plus **unwrapped** phase gives an injective coordinate there. The wrapped phase and a single complex reading do not supply the winding count. This conclusion needs no assumption about behavior on the critical line.

## Paying for all omitted primes and powers

Use [Hecke transport and the reciprocal-root bound](../picard_transport/TRANSPORT.md) for each actual normalized pair. The roots have moduli between q^(−1/2) and q^(1/2). Thus |Pₖ(c)|≤q^(k/2)(1+q^(−k)). For known split primes through 484 compute k≤8 with balls. For remaining powers k≥m (m=9 or 1 respectively), put t=q^(−7/4). Their mass costs at most 4(1+1/q)tᵐ/[m(1−t)]. For D replace 1/m by log(q)/2. Use the difference d−ωb before relaxing either sum. In the final speed estimate only D remains. The first draft subtracted an upper mass bound, which can underestimate the error. [Original script digest](first_analytic.pin) and [superseded estimates](first_winding.json) record that mistake. Discard their three speed fields. [Corrected estimates](winding.json) use D/A. Neither sign test nor the phase cone changed.

The sum past N=100000 includes every integer above N. Multiply 4(1+1/N)/(1−N^(−7/4)) by (4/3)N^(−3/4). For D also multiply by (log N+4/3)/2. Both integral tests use decreasing functions there. [First calculation](winding.py) uses trial division and [transfer](cross.py) a separate sieve with the signed odd anchors inherited from [the raw panel](../picard_raw/euler.py) and [fourth window](../picard_clock/WINDOW.md). Other windows share methods, not coefficients. [Lean](Turn.lean) checks the local denominator difference, margin identity and dot-product algebra only. The argument above and all interval bounds are outside Lean.

Carrier: software_orbit
Geometry: the two spectral edges of a radial Mellin transform and a phase test for the remaining wave
Tape-native loop: integrate spatial and radial signals, read the Euler product, seal observations and compare normalized phases
Repro: bash replay.sh
Hardware dependency: none
