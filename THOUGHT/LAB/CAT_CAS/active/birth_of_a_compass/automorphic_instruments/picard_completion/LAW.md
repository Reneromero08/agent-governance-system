# The imaginary part forgets the energy

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows

Research-Gate: diagnostic mathematical argument, counterexamples and enclosure costs.

## Independent observables in a supplied space

Use a pure full-level spherical Gaussian Hecke cusp form, normalized with unit coefficient one, real coefficients cμ and real spectral parameter r. Write ρ=|μ| and take one representative per Gaussian unit orbit. The instrument selects h a positive multiple of four, fixed across two spectra. Put y=exp(u) and K*(x)=exp(πr/2) Kᵢᵣ(x). Use the complex angular harmonic with the negative phase convention. In the notation of [De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=21), remove the unit factor four.

    L(s) = Σ cμ exp(−ih arg μ) ρ^(−s)
    F(u) = y^(h+1) Σ cμ conjugate(μ)^h K*(2πρy)
    J(s) = ∫ exp((s−1)u) F(u) du,      H(s) = J(s)/L(s)

L comes from the prime factors. F is a normalized horizontal derivative at the vertical axis. The derivative acts on the Fourier plane wave, with a fixed power of 2πi removed. We compute J on both sides of height one without imposing any reflection. The unknown applied harmonic is part of the sender, as is the radial kernel. This is access to a spatial observable in addition to gas samples. A fixed multiplicative spatial normalization cancels below.

## The inference

Take Q(s)=H(s+2)/H(s). The reader is given the shift 2 and tests real polynomial dependence. If Q is quadratic, set Q(s)=C((s+h)²+r²) by completing the square whenever C>0 and the roots are nonreal. At s=x+it,

    Re Q = C((x+h)²+r²−t²)
    Im Q = 2C(x+h)t.

The curvature is [Q(x)−Re Q(x+it)]/t². On the training stencil its interval excludes zero. No affine or constant law can fit. The imaginary part then gives h=Im Q/(2Ct)−x, followed by r²=Re Q/C−(x+h)²+t². Intersect the two opposite heights before solving. Conditional on an integer shift center, only h=16 remains. The exact spectral model below supplies an existence witness. Finite interpolation alone never rules out higher degree.

**The transferable constraint** is Im Q/t=2C(x+h). Varying r shifts the real part by a constant while the entire imaginary response stays fixed. For nonzero t and x+h this supplies a scale C from one complex quotient, without r. In particular two readings a,b at possibly different energies must obey

    Im Qₐ (x_b+h)t_b = Im Q_b (xₐ+h)tₐ.

This tests a shared instrument. An independently fitted scale per spectrum would remove the test. For a superposition with different r, the spatial completion does not generally factor out of the sum. The result applies to individual eigenparameters and to linear combinations at a common parameter with the same normalization.

## Why the observed quadratic extends

This argument uses the supplied spatial model independently of fitting. For Re s ≥ 15, absolute convergence permits changing variables v=ρy in each term. The gas factors out of J. The remaining H is the Mellin integral of K*(2πv) with measure v^(s+h) d log v. The [modified Bessel equation](https://dlmf.nist.gov/10.25#E1) reads

    (v d/dv)² K* = ((2πv)²−r²) K*.

Integrate by parts twice. At infinity there is exponential decay. At zero the kernel and its logarithmic derivative have at most logarithmic growth for real r. Equivalently the bounds from the bilateral integral and its derivative suffice in this half-plane. Thus

    H(s+2) = ((s+h)²+r²) H(s)/(4π²).

The extra coordinate measured at a prime and the shift polynomial have different origins. Hecke multiplicativity makes the Euler sensor possible. The radial differential equation fixes the shift polynomial. Any series with the same kernel, phases and absolute summability would obey the same cancellation if measured by its own Dirichlet sum. Consequently the polynomial by itself does not identify the prime law or the Gaussian field.

## The ambiguity left by the shift

For a law C((s+h)²+r²) with C>0, one solution is

    G(s) = (2√C)^s Γ((s+h+ir)/2) Γ((s+h−ir)/2).

The gamma recurrence checks this directly. Multiplying G by **any** nonzero two-periodic holomorphic factor leaves Q unchanged. In particular exp(0.01 cos(π(s−17))) changes the unit-step quotient at the two training bases by exp(−0.02 cosh(πt)). Both changes were tested on fresh integrals. Even knowing *all* unit-step quotients could still leave period one.

A stronger counterexample works for any finite set of additional exact evaluations. Let w=exp(2πis). Choose a nonzero Laurent polynomial P vanishing at every observed w, including the endpoints of each extra ratio. Then exp(P(w)) agrees with one there and is one-periodic. To impose real symmetry, include the conjugate arguments and use a polynomial in cos(2πs) with conjugate roots. This version is even about 1 and preserves the reflection law as well. It changes the normalization elsewhere. For a finite adaptive test take the realized path. This is a counterexample for unconstrained analytic multipliers, without claiming the modified functions come from normalized cusp forms.

### Growth restores uniqueness up to one constant

Suppose H is holomorphic on a right half-plane, obeys the **exact** shift there and has at most polynomial vertical growth uniformly across one closed strip of width two sufficiently far right. This is automatic for the absolutely integrable Mellin kernel above, by taking absolute values at the two edges and splitting at v=1. Then R=H/G is holomorphic there and extends to an entire function by period two. By [vertical Stirling asymptotics](https://dlmf.nist.gov/5.11#E9) the reciprocal of the gamma pair on this strip grows at most as a polynomial times exp(π|t|/2). The nth Fourier coefficient of R over a full period may be evaluated on any horizontal translate by Cauchy's theorem. The factor exp(−πins) has magnitude exp(πnt). For n>0 send t to negative infinity, for n<0 to positive infinity. Every nonconstant coefficient vanishes. Thus H is a constant times G.

More generally a bound on R of exponential type strictly less than π on this strip suffices. The threshold for this last statement is sharp by exp(πis). The normalization of K* gives the constant exp(πr/2)/(4π^h) when C=1/(4π²), by the [Mellin integral](https://dlmf.nist.gov/10.43#E19). This constant is not learned from Q. Its absolute prediction was separately checked after scoring.

## Reflection is another constraint

At two opposite heights the reader tests identity, negation, conjugation and negative conjugation. The measured F selects conjugation. The spatial explanation extends the [cosine and sine argument](../picard_pair/PAIR.md). Inversion on the vertical axis exchanges y with 1/y and reflects the horizontal direction up to a sign. In the degree-h horizontal Taylor term the highest angular harmonic transforms by conjugation, since lower angular orders multiplied by radial functions cannot reach h. Horizontal scaling y^(−2h) is canceled by the derivative normalization y^h on the two sides. The sign from reversal disappears for h divisible by four. Real Fourier weights give F(−u)=conjugate(F(u)). This uses the supplied spatial inversion symmetry of the underlying full-level form. The numerical grid never folds the negative side.

Cusp decay now holds at both ends. J is entire and J(s)=conjugate(J(2−conjugate(s))). The conjugated function corresponds to the opposite angular character. Combined with the previous identities this yields the exchanged completion with center 1. The argument uses global group symmetry. Two pairs of spatial readings could not establish that symmetry on their own.

## Bounds for the actual measurements

[Spatial grid](field.py) · [Meter](meter.py) · [Absolute comparison](absolute.py)

Use the [previous spectral construction](../picard_clock/REPORT.md) on lines four and five. At a=2+i, W(a)=1, the oriented coefficients are the even Cμ plus or minus d Wμ with d²=(1+C(a²)−C(a conjugate(a)))/2. The gas uses the other expression d²=C(a)²−C(a conjugate(a)). Both derive from the same spectral enclosures. The shell bound |cμ|≤√2 ρ² and prime-root bound √q at prime norm q follow from [the Hecke growth argument](../picard_transport/TRANSPORT.md). At norm m there are at most √m representatives by counting positive integer real parts in a quadrant.

* **Gas.** Keep 93 prime factors of norm ≤484 with all powers. Write σ=Re s and d₀=(σ−1)/2. Each missing log factor costs ≤4q^(−d₀) by two geometric majorants. Using even q representatives per norm as an upper bound gives total ≤4·484^(2−d₀)/(d₀−2). Multiply the retained modulus by exp(bound)−1. The independent direct coefficient comparison pays 2√2·22^(5−σ)/(σ−5) beyond radius 22.
* **Radial values.** Evaluate the [bilateral integral kernel](https://dlmf.nist.gov/10.32#E9) with Arb at the center. Charge motion on ±10⁻¹⁰ using the [shifted derivative bound](../picard_mellin/MELLIN.md). For angle α and v=x sin α it costs at most exp(66α−v)(α√(π/(2v))+1/v) per unit change of r. Use the smallest of seven bounds. For x>205 the unshifted absolute estimate 10⁴⁶ exp(−x) suffices. For the two independent reflection nodes only, keep through radius 22. With β=2πy sin(1.1), the first omitted shell costs ≤3 y^(h+1) 23^(h+4) exp(66·1.1−22β)√(π/(44β)). The subsequent ratio is ≤(24/23)^(h+4) exp(−β). This counts both orientations, ≤(j+1)² octant points per shell and the coefficient bound.
* **Spatial tail.** The integrated prefix keeps radius ≤10. Put k=h+σ. After shifting the K contour, its absolute envelope at v=ρy is exp(66α−bv)√(π/(2bv)), b=2π sin α. Integrating against v^k d log v costs ≤exp(66α) B(k,b), where B=√(π(k−1)!(k−2)!/2)/b^k by Cauchy–Schwarz on the two neighboring integer powers. Use α=atan(k/66) and multiply by 2√2·10^(5−σ)/(σ−5) for the omitted coefficients. This estimate imposes no reflection or gamma quotient.
* **Whole-line quadrature.** On either strip edge |Im u|=0.6, use b=2π cos(0.6) and the unshifted kernel. The prefix absolute coefficient sum after radial rescaling is below 2 for σ≥15. The edge integral costs N=2·10⁴⁶ exp(0.6|t|) B(k,b). Fourier contour shift bounds the trapezoid error at mesh 1/64 by 2N/(exp(2π·0.6·64)−1). No sampling symmetry is used.
* **Mesh ends.** Before rescaling the finite sum of absolute weighted coefficients is bounded by A=√2·100·10^(h+3). Below log height −3 use angle 0.02 and drop exponential decay in y, bounding the omitted increasing mesh by A√(π/(2b)) exp(66·0.02−3(k−1/2))/(k−1/2), b=2π sin(0.02). Above 4.5 use y>90 and kernel ≤10⁴⁶ exp(−5y). Integrating the decreasing majorant costs ≤A·10⁴⁶·90^(k−1) exp(−450)/4 by its log derivative since k≤39. Grid and measurement boxes round outward in units of 10⁻¹⁶.

## What the rational audit proves

For each quotient J₂L₀/(L₂J₀), [audit.py](audit.py) checks complex derivatives over the independent input rectangles with rational intervals. For each variable z the derivative is ±Q/z. Neither coordinate of that derivative can vanish anywhere in these boxes. By the Cauchy–Riemann equations both output coordinates are therefore monotone separately in all eight input coordinates. Their extrema occur among the 256 corners. Rational corner evaluation encloses both, including the orientation control. This audit starts at the measurement boxes. It does not re-prove spectral occupancy or isolate the true correlations between errors.

[FormalGen](kernel.json) checks [four algebraic lemmas](Shift.lean) on curvature, common scale, energy differences and cancellation. Analytic arguments, discovery and numerical verification remain separate.

Carrier: software_orbit
Geometry: Mellin ratios, degree and the ambiguity of periodic factors
Tape-native loop: certify line, infer shift, predict complex measurements, audit alternatives
Repro: bash replay.sh
Hardware dependency: none
