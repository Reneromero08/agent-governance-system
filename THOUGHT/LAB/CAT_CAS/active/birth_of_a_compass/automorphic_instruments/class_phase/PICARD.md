# Transfer to oriented Picard prime factors

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar

Research-Gate: diagnostic corollary after the class-phase exercise. No fresh measured Picard directions.

The two-calibration problem in [the last Picard test](../picard_aperture/REPORT.md) used a real radial projection. Here deliberately keep the complex fourth harmonic. Assume the [paired completion](../picard_pair/PAIR.md) and [Hecke convention](../picard_transport/TRANSPORT.md). On Re s=1 the full completed fourth harmonic is real because conjugation and reflection both yield the opposite harmonic at the reflected argument. The same applies separately to order −4.

Remove all multiples of just one Gaussian prime λ, including every power. Put N=|λ|², ρ=√N and θ=arg λ. In the order +4 channel the factor multiplying the full completion on the line is

    P(z)=1 − (aλ/ρ) exp(−4iθ) z + exp(−8iθ) z²/N,     z=exp(−it log ρ).

The order −4 channel has the conjugate coefficients. Given both readings at positive t, conjugating the second projective direction supplies the first at negative t. Thus **nine paired directions** supply the signed data of the [phase theorem](LAW.md). Require all sampled underlying values to be nonzero. Before dividing by a complex gamma factor the observer needs the actual completed values or their correctly calibrated phase.

For clarity, with unknown complex coefficients the cleared sum is still a sum over both signs of the same nine angles. Its two sets of coefficients are now conjugates up to the root signs. The negative indices must be observed or supplied by the second channel. They cannot be inferred by conjugating the first channel itself. The [central recurrence check](transfer.py) substitutes (a log N−b log M)/8 and covers the same scale range continuously. For N,M in 2,5,9,13,17 the central coefficient is strictly separated from zero. The positive frequencies log √N are pairwise incommensurate by prime factorization. Stability and normalization at z=0 then give uniqueness exactly as in the real case.

**Which prime?** The recovered quadratic coefficient has modulus 1/N. Multiplying it by N gives the eighth angular phase, separating conjugate split ideals even if their first trace vanishes. A real eighth phase for a split prime would force λ/conjugate(λ) to be a Gaussian root of unity, contradicting distinct ideals. At 2 and 9 there is one ideal. Given the orientation, the linear coefficient yields the real trace.

**Which prior is safe?** A real determinant-one local polynomial is zero-free on the closed observation disk if |aλ|<ρ+1/ρ. For |aλ|≤2 the two reciprocal parameters have modulus one. Otherwise the larger modulus is the unique root x>1 of x+1/x=|aλ|. Use the increasing branch. [The transfer audit](transfer.json) checks the actual inherited coefficient enclosures. Across the seven occupied windows and eight ideals the minimum slack exceeds 0.7303. Taking the other reflected eigenbranch permutes the list. This uses the previous window and Hecke certificates for verification. It supplies no readings to the class-phase reader.

**Open acquisition problem.** Can one obtain the signed directions from the spatial wave after removing all multiples of λ before transformation, with errors small enough to separate all compatible phase laws? A replay that divides by a factor computed from the answer would fail the test. Neither nonvanishing at these ticks nor a finite-precision Picard decoder follows from this transfer.

Run `sha256sum -c transfer.sha256` and `taskset -c 8-11 nice -n 14 python -B -O -W error transfer.py --check` after the main replay.

Carrier: software_orbit
Geometry: complex directions under reflection and a prime deletion
Tape-native loop: infer scale and local polynomial, distinguish unresolved characters by one new direction, predict complex gas
Repro: bash replay.sh
Hardware dependency: none
