# What the phase cannot tell us

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access

Research-Gate: diagnostic mathematical argument and counterexample. No optimization.

## Model and measurements

Use a finite convex mixture of normalized full-level spherical Gaussian Hecke cusp forms with real local traces and real spectral parameters r. Divide the unit sum by four. Keep the mixture fixed as the angular order changes. For a single form write

    Lₙ(s) = Σ cμ exp(−in arg μ) |μ|^(−s),   n ∈ 4ℤ,

one representative per unit orbit. Write bₙ(m) for the coefficient grouped by norm m. The observation is the mixture average. Products and functional equations apply to the pure components first. See [De Clerck, Hartnoll and Yang, equations 79 and 89–95](https://arxiv.org/pdf/2507.08788#page=21) and the [normalization and absolute tail proof](../picard_raw/LAW.md).

### Why no finite precision in the right half-plane can bound the order

Fix finitely many channels aᵢ+bᵢn with aᵢ ∈ 4ℤ and bᵢ integral. Given any positive tolerance, there are arbitrarily large positive shifts n ↦ n+4k that change **all** these functions by less than the tolerance uniformly on Re s ≥ 7. This holds with the same underlying forms and weights.

Indeed, by the [coefficient bound](../picard_transport/TRANSPORT.md), |cμ| ≤ √2 |μ|². At norm m there are at most √m unit orbits, by choosing a representative with positive real and nonnegative imaginary part and counting its possible integer real parts. The absolute contribution is ≤ √2/m². Discard a common tail paying twice its bound. For the finitely many remaining angles choose k making every exp(−4ik arg μ) arbitrarily close to one. Partition their finite product of circles into small boxes and take differences of two iterates in one box. As the boxes shrink either the return times are unbounded or some positive time is an exact period and all its multiples work. The fixed powers bᵢ preserve convergence to one. Multiply by the finite absolute sum to pay for the prefix.

Even a finite adaptive transcript of exact replies with positive error allowances admits another order. Fix its realized queries, take the minimum allowance and apply the argument to this path. The same replies can be returned under that alternative. This is a worst-case obstruction with adjustable bounded errors, not equality of the exact functions. It does not cover zero-error access, a prior finite menu, nonlinear settings in n, or the extra observation below.

### Three unlabeled views recover a transferable invariant

At norm 5 let θ = arg(2+i), with A and B the two averaged real traces above 5. With unknown offset a and common step n, the three points are

    zⱼ = (A+B) cos((a+jn)θ) − i(A−B) sin((a+jn)θ),    j=0,1,2.
    z₂ = τ z₁ − z₀,    τ = 2 cos(nθ),    u = τ²/4.

The linear shift in the basis z₀,z₁ has determinant one and trace τ when D = det(z₀,z₁) ≠ 0. Using complex values as real vectors,

    det(z₁,z₂) = D,             det(z₀,z₂) = τD.

Each determinant is twice a signed area with the origin. Either false middle requires (τ+1)D=0. For nonzero n, τ=−1 would make θ/π rational. But exp(2iθ)=(2+i)/(2−i) is not a root of unity, since these are nonassociate Gaussian primes. Thus there is just one middle up to reversal. Common invertible real-linear changes multiply all areas by a single nonzero factor and preserve the recurrence. The subsequent split-prime predictions use the original quadratures. Equal reflected weights can give A=B and collapse the plane to a line. The area test then abstains.

[Reader](reader.py) checks adjacent areas and intersects the two usable coordinate ratios for τ. [Rational audit](audit.py) verifies that **all** determinant intervals exclude zero here, so no rival was dropped by an abstention. Both middle coordinates exclude zero. Extrapolate in either direction by τ times the endpoint minus the middle. At the physical step itself, on any other fixed mixture,

    Re E b₃ₙ(5) = (4u−3) Re E bₙ(5),
    Im E b₃ₙ(5) = (4u−1) Im E bₙ(5).

These are triple-angle identities. [FormalGen](kernel.json) checked the two determinant identities and the triple-angle algebra in [Lean](Clock.lean), including a rejected mutation. The spectral argument, data access, inequalities and interval arithmetic are outside that proof.

### A count without an order

In a target mixture let x=bₙ(2), Z=bₙ(5)=X+iY per component. The phase at 1+i is a common sign. The [local Gram argument](../picard_raw/LAW.md) uses norms 1,2,4,8,16 to certify independence of 1,x,x²−1 on tapes A and B. Let Π project onto their span. Norms 5,10,20 give P=‖ΠX‖², Q=‖ΠY‖², T=⟨ΠX,ΠY⟩. Put H=E bₙ(25). The local square law gives

    Re H = (1−1/(4u)) E X² + (1/(4(1−u))−1) E Y² + 2(1−2u),
    Im H = 2 E XY.

If R=E|Z−ΠZ|² ≤ 0.03, the two true squared norms exceed P,Q by nonnegative amounts totaling ≤ 0.03 and |Im H/2−T| ≤ 0.015. [Transfer](transfer.py) uses the earlier one-dimensional last-column identity and fixed split at Q=1.55 to sharpen this enclosure. It propagates the entire measured interval in u by rational arithmetic. On A the real discrepancy is at least 0.01753252. Hence R>0.03 and at least four components are necessary, since three independent columns would span a three-atom space. No upper limit on n or continued value enters. This conclusion counts joint components, without specifying the cause of the residual or the number of energies.

## A single different observation bounds every order

Supply the completion law for each component at the physical step. Put h=|n|,

    Gₙ(s) = π^(−s) Γ((h+s+ir)/2) Γ((h+s−ir)/2),
    Gₙ(s)Lₙ(s) = Gₙ(2−s)L₋ₙ(2−s).

For n divisible by four the shift from −5 to 7 avoids gamma poles even at r=0. Six gamma recurrences give

    Lₙ(−5) = Pₕ(r) L₋ₙ(7),
    Pₕ(r) = ∏_{j=−5,−3,−1,1,3,5} ((h+j)²+r²)/(2π)².

The unit term and the same absolute majorant imply Re L₋ₙ(7) ≥ 1−√2(ζ(2)−1) > 0.08. Each Pₕ(r) ≥ Pₕ(0), so even for a mixture with different spectra the observed real part at −5 is at least 0.08 Pₕ(0). This grows strictly for h≥8 and tends to infinity. A finite upper enclosure therefore yields a finite menu. Signed mixtures or unknown normalization can defeat this argument.

The surviving half-traces are distinct for different nonnegative orders by irrationality of θ/π. With nondegenerate area and refinable gas measurements they can be distinguished in finitely many observations. For example, demodulate at norm 5, pay the absolute tail first, choose a spacing avoiding aliasing on the finite prefix, then average enough points to suppress every other frequency by the geometric sum bound. Choose the measurement error small enough after multiplication by 5^(7/2). In this example the original grid already suffices. Simultaneous reflection and reversal of all angular signs preserve the data.

### How the extra observation was obtained

[Spatial integration](spatial.py) uses the even coefficients of the fourth line and the actual instrument setting, without using any gas readings. For positive n=16 put y=exp(u) here, with u now log height. Sum over a≥b≥0, μ=a+ib nonzero, multiplicity w=1 on axes and diagonals and 2 otherwise. For the reflection-even coefficient Cμ set

    F(u) = y^(n+1) Σ w Cμ Re(μⁿ) exp(πr/2) Kᵢᵣ(2π|μ|y).

At real s this cosine channel gives the same real part for both orientations. As in the [degree-four proof](../picard_pair/PAIR.md), angular harmonic n first occurs in horizontal degree n. The radial height change under inversion cannot introduce this harmonic from lower degrees. The degree-n horizontal scaling and the yⁿ factor give F(u)=F(−u) since n is a multiple of four. By the [Bessel Mellin formula](https://dlmf.nist.gov/10.43#E19), initially in absolute convergence and then by the rapid decay at both ends,

    ∫ exp((s−1)u) F(u) du = M(s) Re Lₙ(s)    for real s,
    M(s) = exp(πr/2) Γ((s+n+ir)/2) Γ((s+n−ir)/2)/(4π^(s+n)).

Here the integral is over the whole line and continuation applies to the cosine series. Evaluate at s=−5 by folding onto the positive half-line. No estimate of this value is extrapolated from noisy gas readings. Access to this high harmonic and its normalization is a strong additional assumption.

**Quadrature charges.** Use mesh 1/80 through |u|=4.5. In |Im u|≤0.6 the series is analytic and evenness extends by the identity theorem. Put Y=exp(|Re u|). The real part of the Bessel argument at radius in [j,j+1) exceeds 4.8jY on the positive side. The integral for K gives the bound exp(−x)√(π/(2x)) at real part x. With w|Cμ|≤1200|μ|, at most (j+1)² octant points and kernel scale below 10⁴⁶, an envelope for the integrand is

    C(0.8) Y^(n+7) exp(−4Y),    C(a)=1200·10⁴⁶ Σ_{j≥1} (j+1)^(n+3) exp(−aj).

On the real line use C(1) and exp(−5Y). Sum to 79 and use a decreasing geometric ratio thereafter. The integral along either strip edge is at most N=2 C(0.8)(n+6)!/4^(n+7). Shifting the Fourier contour bounds each nonzero sampling harmonic k by N exp(−2π·0.6·80|k|), giving total error ≤ 2N/(exp(2π·0.6·80)−1). The decreasing real mesh tail is bounded by its integral from Y≥90, where the log derivative of Y^(n+6) exp(−5Y) is ≤ −4. Together these charges are below 10⁻²¹ before division by M.

The 172 retained norms use the [shifted derivative bounds](../picard_mellin/MELLIN.md) at r within 10⁻¹⁰ of center. For x>160 charge 10⁴⁶ exp(−x). For omitted shells j≥22, set α=1.1, v=2πY sin α. Before multiplication by Y^(n+1), charge the first shell by 1200·23^(n+3) exp(66α−22v)√(π/(44v)) and use ratio (24/23)^(n+3) exp(−v). All enclosures include rounding. [Cross-check](cross.py) instead uses 93 Euler factors at 7 and a bound on omitted primes. These paths share the spectral inputs and the supplied arithmetic model.

Carrier: software_orbit
Geometry: angular harmonics and the residual outside a local moment span
Tape-native loop: certify disjoint calibrator, infer phase, transfer to sealed gas boxes, verify predictions and limits
Repro: bash replay.sh
Hardware dependency: none
