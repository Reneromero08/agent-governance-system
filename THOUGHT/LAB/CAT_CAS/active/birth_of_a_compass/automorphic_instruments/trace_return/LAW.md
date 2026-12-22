# An isometry can reveal a scale without revealing its signs

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail

Research-Gate: diagnostic theorem and counterexample. The general separation bound and five-mode corollary are retrospective. No optimization.

## A length that crosses the boundary

Work in the real space of eigenform coordinates with inner product the average of coordinate products. Let uₙ be the vector of n-th coefficients, u₁ the unit constant vector, and X(y)=Σ uₙ exp(−2πny). Assume ‖uₙ‖≤n². This loose bound follows here from the weight-two good-prime estimate |aₚ|≤2√p, the two reciprocal normalized roots at good primes and |a_N|=1 at prime level. In particular |aₙ|≤τ(n)√n≤n². The operative assumption is just the envelope.

For h=60 suppose the low wave returns under an unknown isometry E by

    X(1/h) = (h²/D) E X(h/D).

We know only coordinates bⱼ=⟨uⱼ,X(1/h)⟩ on a spanning set B. Its Gram matrix is G. Then bᵀG⁻¹b=‖X(1/h)‖². Indeed G⁻¹b gives the expansion coefficients of the wave. The same formula gives the norm of the projection if the set does not span. Losing an uncaptured direction can break the conclusion. The ordinary mean measures only the coordinate along u₁. Opposing signs in E may cancel on that coordinate.

**Claim.** With this envelope and full coverage, D ↦ (h²/D) ‖X(h/D)‖ increases strictly on [32,105]. Adjacent integer levels differ by more than 6 × 10⁻⁶ in absolute length for any fixed coefficient sequence. No simultaneous diagonalization is needed for this part.

Put a=2πh/D, ρ=exp(−a). Then a>3.5 and ρ<1/32. The predicted length is h/(2π) times the norm of V=a Σ uₙ ρⁿ. Absolute convergence permits differentiation. Write

    V = aρ (u₁+R),     V′ = −(a−1)ρ (u₁+S).

The first omitted term and a geometric ratio give ‖R‖≤(4/32)/(1−9/128)<0.14. For S use (na−1)/(a−1)≤1.4n to give ‖S‖≤1.4(8/32)/(1−27/256)<0.40. Consequently

    −d‖V‖/da ≥ (a−1)ρ (1−0.14−0.40−0.14·0.40)/(1+0.14)
               > 0.35 (a−1)ρ.

The last factor (a−1)ρ decreases over the interval and exceeds 10/150000 at the largest a. Also h/(2π)>9 and adjacent a values differ by more than 360/105². Multiplication gives the claim.

**Finite certificate.** Keeping only the first five high modes costs less than 1.3 × 10⁻⁶ in length. Bound the remainder by 10·3.5 Σₙ≥₆ n² /32ⁿ, since a exp(−na) decreases. With low measurement length error below 10⁻⁶, the sum of two candidate error allowances is below the spacing. Apply this argument to the common five-mode truncation, which itself satisfies the envelope. Unmeasured high coefficients can vary independently between candidates. This is a sufficient condition for uniqueness, without requiring a catalogue. It does not say that five is minimal or that five low measurements suffice.

[Arithmetic checks](rigidity.py) verify constants and the charge on each observed b. The triangle bound is √(Σ |(G⁻¹)ᵢⱼ| eᵢeⱼ), with eᵢ from quantization and truncation of the low series. The worst observed bound was 56 × 10⁻¹². Recomputing with just the first five high modes gave the same nine levels. The earlier sealed reader used 17 high modes.

## What remains invisible?

Drop the requirement of a bounded prime-level newspace. Fix a normalized weight-two eigenform f of level N in the test with Fricke eigenvalue w. Pick a prime r>410 away from N. On the span of f and r f(rz) the level Nr Fricke operator exchanges the two vectors multiplied by w. This follows by substituting z ↦ −1/(Nr z) into the level-N formula. Thus

    f₊(z) = f(z) + r f(rz),     f₋(z) = f(z) − r f(rz)

have opposite Fricke signs at the **same** larger level. Their coefficients agree below r. Each is still an eigenwave for all Hecke indices coprime to r with the original eigenvalues. One can choose either lift independently on each line, restricting attention to the selected subspace. All the supplied small-index traces therefore agree. The two truncated spatial observations through 410 agree exactly as well. At r=1009, each added full spatial term at either height contributes below 10⁻²⁸ even with the insertion factor 17², by the same Fourier tail bound. This is a bound on the perturbation, not a general statement about rounding at quantizer edges. A targeted measurement of the r-th coefficient distinguishes the two lifts by 2r. An arbitrarily large r defeats any fixed finite Fourier cutoff.

These lifted systems violate the newspace and level assumptions. No ambiguity inside the nine-space experiment follows. The example demonstrates why identifying a reflection without declaring allowed hidden systems is ill-posed.

## Relation to the earlier experiments

At [Picard](../picard_translates/REPORT.md) one even channel hid a route through an odd wave. Here the full matrix of discrepancies is

    Gᵢⱼ − Gᵢ₁ G₁ⱼ = ⟨(I−P)uᵢ,(I−P)uⱼ⟩,

where P projects onto u₁. Its rank equals d−1 when the probes span d directions. This sharpens a general rank inequality in the [Compass handoff](../../../../../_refactor/handoffs/COMPASS-20261222154128.md) by using the same calibrated vectors on both sides and a positive inner product. In the absence of spanning, the rank gives only the accessible hidden dimension. Nonlinear reporting or independent unregistered coordinate changes need not preserve it.

[Three Lean checks](Clock.lean) cover the two-sign identity, the two-dimensional inverse metric numerator and the sign exchange algebra. The derivative, envelope and automorphic inputs are ordinary mathematical arguments.

Carrier: software_orbit
Geometry: trace pairing, dimension lost under projection and reflection isometry
Tape-native loop: separate trace moments and spatial observations, predict products, verify paths
Repro: bash replay.sh
Hardware dependency: none
