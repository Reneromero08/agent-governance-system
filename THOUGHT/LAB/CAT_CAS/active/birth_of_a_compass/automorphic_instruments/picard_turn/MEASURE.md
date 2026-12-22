# Two measurements of the periodic correction

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise

Research-Gate: diagnostic replay of a frozen phase forecast. No optimization.

Use the occupied first window, r=64.45547594040859±10⁻¹⁰, the [normalized Hecke pair](../picard_pair/PAIR.md) and the unit-invariant convention there. For the positive branch c=C+dW let G_h use exp(−ih arg m) and K*(x)=exp(πr/2)K_ir(x). Sum over Gaussian integers modulo units. At y=exp u define

    F(u)=y^(h+1) Σ c(m) m^h K*(2π|m|y),
    J=∫ F(u) exp((1−w)u) du,       w=4.5+iT.
    M(v)=∫ y^(v+h) K*(2πy) du.

The horizontal harmonic of degree h first appears at that Taylor order. Under spatial inversion the height change depends on horizontal radius alone. Hence lower angular terms cannot contribute at degree h. Horizontal conjugation reverses angle and the sign disappears for h=4,8. Thus F(−u)=conj F(u) on real u, with conjugate argument for the analytic extension. The [spatial integration](spatial.py) uses direct values down to u=−0.1. Nine overlap checks per order through zero compare the two representations. Lower points use this supplied inversion. The odd chart gives d²=2−W(11,2)−3(W(4,3)/2)². Rebuild the first 44 even coefficients by Hecke transport (all overlap) and use the even chart beyond, up to radius 22. For representatives x≥y≥0 multiply C Re(m^h)+i dW Im(m^h) by two off axes and diagonals. The [gas](gas.py) uses its own odd table and d²=C(2,1)²−C(5,0). The routes share the underlying spectral and geometric assumptions.

After sealing, [compare](grade.py) J/M(2−w) to G_h(w) times the [predicted quotient](../anonymous_return/PICARD.md). Indeed unfolding high on the right and continuing implies J=M(2−w)G_{−h}(2−w)=M(w)G_h(w). This implication explains the test. It was not used to generate J. The [isolated radial integrals](single.py) converge on both sides since Re(v+h)>0. For grading use the [Mellin integral](https://dlmf.nist.gov/10.43#E19)

    M(v)=exp(πr/2) Γ((v+h+ir)/2) Γ((v+h−ir)/2)/(4π^(v+h)).
    s=w/2,   B=π^(−4s) ∏ Γ(s±h/2±ir/2)   (four signs).
    M(w)/(M(2−w) B) = [cosh(πr)+i sinh(πT)]/2.

The last equality follows by [gamma reflection](https://dlmf.nist.gov/5.5#E3) since h/2 is even. The phase on this line equals

    arctan exp(π(T−r)) − arctan exp(−π(T+r)).

Check by tangent subtraction and the positive real part. Its derivative is π/2 times the sum of sech(π(T−r)) and sech(π(T+r)). Each integrates to π/2 over the real line. The two transitions are radial and independent of either angular order. The figure drops the second arctangent near +r, below 10⁻¹⁷⁰ radians.

## Error ledger

* **Radial kernel.** Use [the existing Taylor bound](../picard_translates/METHOD.md) at x>4, direct balls below. In the [whole-line Bessel representation](https://dlmf.nist.gov/10.32#E9) shift by i(π/2−a). With v=x sin a the value is bounded by exp(66a−v)√(π/(2v)). Spectral differentiation replaces the square root by a√(π/(2v))+1/v, using cosh t≥1+t²/2. With a=.02 this also controls the omitted small kernel endpoint u<−32 by exp(66a−32)/√(4 sin a)<2×10⁻¹³ on the mesh, since h+Re v_arg≥1.5. Here v_arg denotes the Mellin argument. The geometric sum is bounded by the integral of the increasing envelope.
* **Unseen Fourier modes.** For j≤|m|<j+1 there are at most (j+1)² unit orbits. [Growth](../picard_transport/TRANSPORT.md) gives |c|≤√2 |m|². At y≥exp(−.1) charge the entire j=22 shell and higher with a=1.1. The starting bound is 2 y^(h+1) 23^(h+4) exp(66a−22v)√(π/(44v)), v=2πy sin a. Successive ratio ≤(24/23)^(h+4) exp(−v).
* **Quadrature.** Use log step 1/80. On |Im u|≤.6 fold the analytic signal to Y=exp|Re u|≥1. There |K*|≤10⁴⁶ exp(−4.8jY) by the real integral with complex argument. Including powers, bound the integrand by B₀ Y¹³ exp(−4.8Y+66·.6), B₀=2·10⁴⁶(2¹²+2·3¹²). After shell two the ratio is ≤(4/3)¹² exp(−4.8)<.3. The same majorant covers the isolated positive half. The isolated negative half costs ≤10⁴⁶ exp(66·.6) in integral by the small-argument Gaussian bound. Thus each strip edge costs ≤N=(2B₀·12!/4.8¹³+10⁴⁶) exp(66·.6). Use [whole-line trapezoidal error, theorem 5.1](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf) of 2N/(exp(2π·.6·80)−1). For Y>54 beyond log height four on the fast ends replace 4.8 by 6 on the real axis and integrate the decreasing envelope. The cost ≤2B₀·54¹² exp(−324)/5 uses 6−12/54>5. Total excluding the isolated small endpoint is below 10⁻⁶⁰.
* **Gas.** Keep 93 prime ideals. For each omitted ideal of norm q use the absolute Euler log bound q^(−7/4)(1+1/q)/(1−q^(−7/4)) from the reciprocal roots. Sum over underlying rational primes through 100000, then bound by four times the integral of x^(−7/4). Total log error ε<0.002632. This adds ε radians to phase uncertainty. An orientation is rejected if |J/(G M(w))−1| exceeds exp(ε)−1 for the entire enclosure using the finite G. Failure to exclude grants no positive identification.

Only the graders use the gamma quotient. Ball serialization widens some intervals and all grades include that loss. File guards deny unrelated reads after imports during numerical acquisition. They are checks within the program, without adversarial isolation. Hash files preserve inputs and outputs and carry no independent timestamp.

Carrier: software_orbit
Geometry: the two spectral edges of a radial Mellin transform and a phase test for the remaining wave
Tape-native loop: integrate spatial and radial signals, read the Euler product, seal observations and compare normalized phases
Repro: bash replay.sh
Hardware dependency: none
