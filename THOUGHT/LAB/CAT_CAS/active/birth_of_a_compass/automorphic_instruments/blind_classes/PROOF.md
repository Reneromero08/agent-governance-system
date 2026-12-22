# Arithmetic source, reflection and numerical bounds

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products

Research-Gate: diagnostic proof and independent verification of the [class transfer](REPORT.md). No parameter fitting or training.

## Infinite arithmetic and the full spatial wave

Use the imaginary quadratic integers O=ℤ[ω], ω=(1+i√D)/2 for D in {23,59,83,107}. They have two units and discriminant −D. We use unique factorization of ideals and the classical correspondence of proper ideal classes with primitive positive binary quadratic forms of this discriminant. [audit.py](audit.py) enumerates all reduced [a,b,c] with |b|≤a≤c and b≥0 at equality, a≤√(D/3). Each list has three elements. In particular the group is cyclic of order three. Our system is a Hecke theta series, see [Hecke's theta construction, §3.4](https://www.math.mcgill.ca/goren/GS/Thetas.pdf#page=11).

For every nonzero integral ideal I, write I³=(α) and set U(I)=α/conj(α). This is independent of the unit and multiplicative. On a principal ideal (z) it is (z/|z|)⁶. The two characters χ send an auxiliary class Q to exp(±2πi/3). Use ℓ=0 or 1 and let

    aℓ(n)=Σ_{N(I)=n} χ(I) U(I)^ℓ,      Lℓ(s)=Σ aℓ(n)n^(−s).

Conjugating I gives a real aggregate. At a rational prime power of exponent j there are at most j+1 ideals, so |aℓ(n)|≤τ(n)≤n. The characteristic local factors at a split prime arise from two unit-modulus weights with product one. The primitive target has a nontrivial class character at ℓ=0 and a nonzero infinity type at ℓ=1.

[Source](source.py). For each field choose Q=(q,ω−t) and a generator of Q³ as follows. Check that the generator has norm q³, belongs to Q and not its conjugate, and that 4q<D so Q is not principal.

| D | q | t | Twice the generator |
|---:|---:|---:|---|
| 23 | 2 | 0 | −3+i√23 |
| 59 | 5 | 0 | 21+i√59 |
| 83 | 7 | 0 | −25+3i√83 |
| 107 | 11 | 3 | 9+7i√107 |

Every ideal in class Q has the unique expression (z)/Q̄ for z in Q̄ up to sign. Its norm is |z|²/q and U(I)=U(Q)(z/|z|)⁶. Include conjugates and the principal class separately. Drop all indices divisible by three **before** computing their phase or adding any coefficient. This constructor needs no generator at 3. The grader starts over in the erased class P=(3,ω) using x+yω on norm shells, including all multiples. It determines whether P Q or P Q̄ is principal by the norm 3q and both congruences. This fixes χ(P) independently of the reader. It checks the original disks by direct exponential evaluation with this second lattice.

For r=3ℓ let

    F(y) = √y Σ aℓ(n)(2πny)^r exp(−2πny).

The three summands over classes correspond to lattices O, Q̄/√q and Q/√q, all of area √D/2. Each weighted Gaussian uses the homogeneous harmonic polynomial z^(2r) times its Gaussian, with a fixed class multiplier and a factor 1/2 for units. For r=0 the zero vectors cancel since the three character values sum to zero. For r>0 each is zero separately. For any planar lattice of area A its Fourier dual is i times the lattice divided by A, by writing the dual basis. Under Fourier transform with kernel exp(−2πi x·ξ), the polynomial times exp(−πt|z|²) gives (−i)^(2r) t^(−1−2r) times the polynomial in ξ times exp(−π|ξ|²/t). This follows by differentiation. Rotation of the dual cancels the phase. With A=√D/2 and t=2y, Poisson summation gives exactly F(y)=F(1/(Dy)). This supplies a proof on all heights, independent of the finite test. Both ends decay exponentially. Mellin integration against y^(s−1/2) dy/y and scaling by D^(s/2) yield

    Λ(s) = (√D/(2π))^s Γ(s+r) Lℓ(s) = Λ(1−s).

The proof uses the identified source, not the observation tape alone. The grader separately checks both signs at log-height offsets ±0.37 by direct full theta sums, strictly excluding the negative sign. Its tail uses the first term n=1025 and ratio (1026/1025)^(r+1) exp(−2πy).

## From 145 complex observations to the equations

[Reader](infer.py). The gas H omits 3|n. With |a(n)|≤n the absolute tail at real part 16 is ≤1024⁻¹⁴/14. Add the actual ball and quantization errors and require <10⁻⁴⁰ per point. Negative t is conjugate. For every trial shift r, use the depleted G defined like F above. For s=16+it its approximation is

    T(y) = √y/(2π) Σ_{t=−144}^{144} Γ(s+r) H(s) (2πy)^(−s).

For y=3ʲ exp(k/10)/√D with j=0,...,3 and |k|≤8, y>0.04. The sum of absolute multiplier norms times the public disk pays all point errors. The following additional bounds include the infinite quadrature and do not use the hidden D.

- Periodize exp(15.5u)G(exp u) with period L=2π. Its Fourier coefficients are the displayed Mellin weights by direct integration. The gamma bound below gives absolute convergence. Thus the untruncated trapezoid adds copies exp(15.5mL) G(y exp(mL)).
- For negative copies use |G(y)|≤2^(r+2)(r+1)! y^(−3/2)/(2π)². Indeed bound Σ n^(r+1) exp(−tn) by integrating x^(r+1) exp(−tx/2) on intervals [n,n+1]. Hence their sum is ≤2·10⁷ exp(−14L).
- For positive copies, at h=y exp(L), use B(h,r,1) below. The ratio of successive weighted bounds is at most exp((16+r)L−2πh(exp(L)−1))<1/2. Charge twice the first. This alias cannot simply be discarded at small heights.
- Rotate the gamma integral by ±1.25 toward decay. Then |Γ(16+r+it)|≤19! cos(1.25)⁻²⁰ exp(−1.25|t|). With |H|<2 and √y (2πy)⁻¹⁶<10¹⁰ the entire dropped frequency sum costs less than 10⁻²⁹. Together with the negative copies it fits 10⁻²⁸.
- A bound for the part of F on multiples of m is B(y,r,m)=m√y t^r exp(−t)/(1−2^(r+1) exp(−t)), t=2πmy, where the denominator is positive. It follows by bounding consecutive terms by their maximum geometric ratio.

For each scale, shift and sign form the defect at k=0,...,8, omitting the vacuous positive-sign row at zero. With Xⱼ=a(3ʲ), the coprime product assumption gives

    F(y) = G(y)+Σ_{j=1}³ Xⱼ 3^(−j/2) G(3ʲy) + tail,     |tail|≤B(y,r,81).

Treat all three unknowns as free and charge both tails. In each row of A X=b, choose the midpoint coefficients, add to the right-hand error the radius of each coefficient times 3ʲ, and include all constant uncertainties. This yields |A X−b|≤e. Exclude a candidate if a single row fails with these caps. Otherwise divide rows by their errors and let C be the left inverse (AᵀA)⁻¹ Aᵀ of this scaled matrix, computed with balls. Each component interval is then (C b)ᵢ ± Σⱼ |Cᵢⱼ|. Reject if outside the caps or if this box violates an original row. Unsolved systems would remain undecided. No rank failures occurred. These are necessary tests. Existence of each surviving law is checked by a source or a [dilation witness](RIGIDITY.md).

## What was learned and what was supplied afterward

Before orientation the reader has inferred only a scale, a gamma shift, a sign and three free local sums per surviving law. A matched singleton pair with shifts 0 and 3 activates a supplied arithmetic model. It solves a²+Db²=108 with b>0, (a−b) divisible by six and 3∤b, then puts w=(a+i b√D)/(a−i b√D). For a direction coefficient v, the measured sums are S=2 Re v and T=2 Re(w v), so v=S/2+i(Re(w)S−T)/(2 Im(w)). At the square remove |v|² from both sums and use w². Reversing w conjugates the answer. The [audit](audit.json) verifies that reversal against the other record and tests omission of the product. It also verifies the angular-mean attenuation directly against both full lattices.

Carrier: software_orbit
Geometry: Poisson duality for three ideal lattices
Tape-native loop: regenerate the source in a second basis and challenge every predicted return
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
Hardware dependency: none
