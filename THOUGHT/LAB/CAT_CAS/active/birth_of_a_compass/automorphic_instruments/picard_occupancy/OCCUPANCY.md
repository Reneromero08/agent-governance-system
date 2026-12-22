# One occupied Picard window with a unique odd wave

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Dirichlet spectral inclusion at the first frozen Study 301 location
OFF-FRAME: one existence proof, no search, optimization or new training data

Research-Gate: diagnostic computer-assisted mathematical proof. No optimization, promotion or new band.

**Result.** Center r₀ = 64.45547594040859. In the closed interval |r−r₀| ≤ 10⁻¹⁰ the all-Dirichlet Gaussian chamber has exactly one spectral parameter, of multiplicity one. Its distance to the center is at most **2.6482741799 × 10⁻¹¹**. In the convention of [Study 301](../picard_tail301/STUDY301.md),

    −0.003777622682212 ≤ A₃₂/A₂₁ ≤ −0.003775704728028
    −0.613307961320729 ≤ A₄₁/A₂₁ ≤ −0.613304415960571.

These are constraints on a nonzero infinite expansion. Neither sign depends on trusting a fitted amplitude. Interpreting these ratios as relative prime branch orientations still needs the paired model. This proves no identity for a completed L-function, no physical black-hole measurement and no count outside this symmetry and interval.

**Provenance.** The [plan](PLAN.md) selected the first of the 16 centers, also the one closest to a sign change, after the old results were known. The radius-34 proposal solve had been tried before fixing the verification design. Existence was the target. The interval uniqueness argument came afterwards. The other 15 windows are untested here. [Proposal](propose.py) uses the center string and supplied symmetries, with no archive coefficient or grade input. It fits the inversion equations via the old solver. [Inclusion](verify.py) trusts only rational input and its own checks, and [isolation](isolate.py) recomputes the first 301 dual certificate without the trial. These are separate arguments using the same operator, center and ball library. This is retrospective, with no claim of discovery from gas alone.

## Why a finite sum can certify an infinite wave

Use the [Gaussian billiard, equations 24 and 27–32](https://arxiv.org/pdf/2507.08788#page=8) with the orientation of [Study 270](../one_digit/STUDY270.md). In upper half-space the chamber is 0 < v < u < 1/2 and y > h = √(1−u²−v²). Use the positive Dirichlet Laplacian with eigenvalue parameter λ = 1+r². The measure is y⁻³ du dv dy. The energy uses y⁻¹ times the Euclidean gradient squared. For y > Y ≥ 1, Poincaré on the fixed horizontal triangle bounds squared L² norm by a constant times Y⁻² times energy. Compactness on bounded truncations gives compact resolvent. The zero trace excludes constants.

Odd reflection in each geodesic face extends eigenmodes across the Coxeter tiling as in 270. Signs agree by orientation, and antisymmetrizing compactly supported tests gives the weak equation across the walls. Interior regularity then gives smoothness. Periodicity and oddness on the axes and diagonal give modes

    f_ab = sin(2πau)sin(2πbv) − sin(2πbu)sin(2πav),  a>b>0.
    q = 2π√(a²+b²),  K(x) = exp(πr/2) K_ir(x).

The decaying Fourier factors yK(qy) follow from separation and square integrability. The torus mode equation propagates each coefficient to all heights, and exponential decay above a fixed slice gives boundedness. Reflection reduces the supremum to this chamber. Thus these actual modes obey 301's hypotheses.

[The trial](trial.json) is a rational linear combination U of 327 such modes with A₂₁=1 and rational r. It solves the interior equation exactly and vanishes on the vertical faces. Only its floor trace can fail. If that trace has magnitude ≤ e, minimize energy in U + H₀¹ to get H. Coercivity on H₀¹ gives a unique minimizer. Test weak harmonicity against the positive parts of H−e and −H−e. Both have zero trace and belong to H₀¹ by cusp cutoff and local trace approximation. They have zero energy, hence |H| ≤ e. The chamber volume is at most 1/8 by integrating y⁻³ from h ≥ 1/√2 over a triangle of area 1/8. Thus ‖H‖₂ ≤ e/2.

For V = U−H the form paired with any H₀¹ test equals the L² pairing with λU, by density from compactly supported tests. This puts V in the operator domain with residual (Δ−λ)V = λH. By the spectral theorem,

    dist(λ, spectrum) ≤ λ(e/2)/(‖U‖₂ − e/2).

The [inclusion record](result.json) gives ‖U‖₂ > 0.09518, e ≤ 1.51493901 × 10⁻¹³ and eigenvalue error ≤ 3.306780224644 × 10⁻⁹. The corresponding r error is at most this divided by 125, since the error in λ is below 1 and r > 64. Include the trial offset of 2.85 × 10⁻¹⁴, rounding outwards.

### Norm from a boundary expression

Writing x = qy, the modified Bessel equation gives

    F(x) = ((x K′(x))² + (r²−x²) K(x)²)/2,     F′(x) = −x K(x)².

On a slab 1 ≤ l ≤ y ≤ b the angular modes are orthogonal with squared norm 1/16. Integrating K² dx/x gives a lower bound (F(ql)−F(qb))/(qb)² per radial factor. Inclusion sums modes of squared frequency index ≤ 100 on [1,4]. Isolation keeps only (2,1) and splits [1,4] into unit slabs. No cancellation from omitted modes can reduce these bounds.

### Whole-floor check

* Use 160 Chebyshev roots in each coordinate mapped to [0,1/2]. Antisymmetry gives 12,720 distinct off-diagonal evaluations. At the nearest patch center c = 29/40,31/40,…,39/40 evaluate K(qc) and the y derivative −q exp(πr/2) Re K_(1+ir)(qc) in 448-bit Arb. The ODE y²w″+yw′+(r²−q²y²)w=0 gives 72 Taylor terms. The patch choice is checked by |h−c| ≤ 1/40.
* On |y−c| ≤ 1/4, Re y ≥ 0.475. [The integral for K](https://dlmf.nist.gov/10.32#E9) and cosh t ≥ 1+t²/2 bound the scaled modulus by 10⁴⁶, since q ≥ 2π√5. Cauchy's estimate bounds the remainder by 10⁴⁶ (10/9) 10⁻⁷². Inflate each node for all coefficients of size ≤ 10, |f| ≤ 2 and h ≤ 1. The damaged coefficient check adds 0.1 to A₃₁ and reaches a defect above 0.0446. The undamaged nodal peak is below 2.18 × 10⁻¹⁴.
* The sum of absolute tensor cosine coefficients bounds the interpolant on the square. For either variable separately on the Bernstein ellipse ρ=3, with the other real, |Re u| ≤ 2/3, |Im u| ≤ 1/3. Thus Re h > 0.55 and |h| < 2 on the positive branch. The integral gives |K(qh)| ≤ 10⁴⁶ exp(−0.55q), absorbing |f| ≤ 2 exp(q/3). The floor modulus is below M = 10⁵². This bound needs only one complex variable at a time.
* The Laurent expansion in the ellipse coordinate bounds the degree N−1 truncation error by M/3^(N−1). For interpolation I at those roots, discrete cosine orthogonality and Cauchy–Schwarz bound its sup norm by √(2N) < 18. Apply 1−I₁I₂ = (1−I₁)+I₁(1−I₂) to the full floor. For each fixed real second coordinate, subtract its first-variable truncation before applying 1−I₁. The error is ≤ 19 M/3^159 uniformly. Reverse the roles for the second partial error. The total extra error is ≤ (1+18)19 M/3^159 < 5 × 10⁻²². This is added to the ball-enclosed interpolant norm. No product decomposition of the floor is used.

## Why two nearby eigenvalues cannot hide in this interval

The general principle is geometric. Normalize every admissible eigenfunction by the same nonvanishing linear functional. If the set has L² diameter less than √2 times its minimum norm, it cannot contain an orthogonal pair. This bounds the total spectral dimension in the interval, even when the normalized waves are not closed under addition. Fixed-parameter simplicity alone could miss distinct nearby eigenvalues.

Here the replay of 301 gives S = sup |ψ| ≤ 333.871 |A₂₁| + 0.000109 S. Thus A₂₁ = 0 forces the zero function. In particular any two independent waves at a single parameter could be combined to violate this inequality. Normalize A₂₁ = 1, giving S ≤ 334. Its first 171 mode bounds are |Aᵢ−pᵢ| ≤ aᵢ + bᵢ S. Form one common template from pᵢ and the kernels at r₀. The [isolation record](isolation.json) gives the following uniform charges on the chamber.

| Source | Sup distance charged |
|---|---:|
| Low-mode errors independent of S | 0.000025162132899 |
| All S-dependent errors including the infinite tail | 0.036141432905300 |
| Moving low kernels from r to r₀ | 0.003903625000000 |
| **Total** | **0.040070220038199** |

Recompute the 301 multipliers and the entire primary bound. Its integer mass is exactly the sum of rounded basis fees times (|pᵢ|+aᵢ), with the common scale removed. Subtract the same fees times |pᵢ| rounded down to isolate the first charge. The second is 334 times the rounded feedback. For the third, move the actual low coefficients to r₀ before comparing them with the template. With α=.06, v=qy sin α, the shifted integral from 301 gives

    |f y ∂r K(qy)| ≤ 2 y exp(66α−v) [α√(π/(2v))+1/v] < 85.

The maximum of this bound is at minimum q and y since v > 1/2. Multiply by 10⁻¹⁰ and sum the coefficient caps 334(⌊√(a²+b²)/2⌋+1). No motion estimate for the high modes is necessary because their entire true value was charged.

On [1,4] the center anchor alone has norm > 0.058 by the flux computation. Moving it to the actual r changes its norm by at most 85 × 10⁻¹⁰ using volume < 1. Every normalized eigenfunction has norm > 0.057. The L² distance between two is at most 2(0.040071)/√8 < 0.029. Orthogonal modes would be more than √2(0.057) > 0.080 apart. This rules out two distinct eigenvalues and a multiple eigenvalue. Combined with inclusion it gives exactly one line.

## Program consequence

[Finite gas samples](../global_compatibility/GLOBAL.md) can conceal a violation of the full reflection law. Here a differential equation, boundary conditions and a uniform remainder control what happens between samples. The arithmetic still needs a bridge. The next test should transport this unique odd line through an actual Hecke action and check whether the action stays inside the line or requires a partner sector. A scalar action cannot be inferred from simplicity in a sector the operator fails to preserve. A wrong transport must be rejectable before interpreting a branch as a prime weight.

## Replay and audit

Run from this directory in the Lab environment with python-flint 0.9.0, NumPy 2.5.1 and SciPy 1.18.0. The proposal is optional. The last two lines below check inclusion and isolation separately. No floating accuracy assumption enters either proof. Changed SVD libraries may produce different proposed integer multipliers and fail replay.

    bash ../compass_cpu.sh -O -W error propose.py
    bash ../compass_cpu.sh -O -W error verify.py --check
    bash ../compass_cpu.sh -O -W error isolate.py --check

The initial proof checks took 35.09 and 12.49 seconds. Exact JSON replays took 32.65 and 13.72 seconds, with peaks 62,336 and 337,460 KiB respectively. One low-priority numerical thread. Times exclude the proposal, archive acquisition, dependency setup and review. The 301 comparison also replayed for all 16 locations. Only the first location's underlying integer certificate was regenerated.

Written proofs with executable interval and integer checks, no proof assistant. OpenCode Go DeepSeek Flash gave text-only critiques. The reviewers saw summaries without all bounds. Their objections about the nonseparable floor and vanishing anchor motivated the explicit partial-error and nonvanishing arguments above. The reviewers did not independently reproduce the computations. The following are worker references in exploration, directed work and fresh review order, each with zero helpers.

    08f3383ec16e6bfa74e9  82637af8582b8e12de6a
    0066b3f9990cc9f497a8  a55b9e5d02c12816b4e2
    37bebf60b508f7fc6b90  3caa6929ed169822c19e

Carrier: software_orbit
Geometry: diameter of a normalized spectral family versus its orthogonality distance
Tape-native loop: enclose a trial, reconstruct the dual template and test the diameter
Repro: bash ../compass_cpu.sh -O -W error verify.py --check
Hardware dependency: none
