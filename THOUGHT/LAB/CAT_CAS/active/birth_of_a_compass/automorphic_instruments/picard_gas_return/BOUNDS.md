# From gas readings to certified intervals

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum

Research-Gate: diagnostic proof for [the return experiment](RETURN.md). No new observations or tuning.

## Finite spectral sampling

At the nominal R₀ use the [Mellin integral of K](https://dlmf.nist.gov/10.43#E19) in the form

    M(s)=exp(πR₀/2) Γ((s+n+iR₀)/2) Γ((s+n−iR₀)/2)/(4π^(s+n)).
    T(u) = Σ_{j=−768}^{768} M(12+ij/4) H(12+ij/4) exp(−(11+ij/4)u)/(8π).

The forward transform of exp(11u) G(u) has positive Fourier sign and equals MH with R₀ in the kernel. All y in the reader are between 0.8 and 17. The quadrature error is <10⁻²⁵ on each real component at R₀, both for the full depleted signal and the finite midpoint series.

Here are explicit bounds. Shell l≤ρ<l+1 has at most 4(l+1) unit orbits. Put disjoint unit squares around lattice points and compare the annulus widened by √2/2 on each side, then divide by four. Thus |H|≤2600 Σ(l+1)² l⁻¹² < 50000, l≥1. For the finite midpoint cosine, sine and radial series the same envelope holds by the grouped coefficient check. The [integral for K](https://dlmf.nist.gov/10.32#E9) gives |K*(x)|≤exp(104−x)√(π/(2x)). Hence |G|≤10⁵⁴ y⁻² using

    Σ l^(n+3/2) exp(−2πly) ≤ ∫₀^∞ t^(n+3/2) exp(−πty) dt.

Each term is bounded by the integral on [l,l+1]. At y≥1 one may instead use 10⁵⁶ y⁻² exp(−πy) by keeping half the exponential. Periodize exp(11u)G with period L=8π. Absolute convergence of its Fourier series follows from the gamma bound below. The infinite trapezoid therefore sums exp(11kL)G(u+kL) over all integer k. Negative copies cost ≤2·10⁵⁶ exp(−9L). Positive copies cost less still since π·0.8 exp(kL)>18kL for k≥1.

Rotate the gamma integral by angle ±θ, θ=1.25, toward decay. For a>0 this gives |Γ(a+iv)|≤Γ(a)cos(θ)^(−a) exp(−θ|v|). The sum of the absolute imaginary arguments of the two factors is ≥|t|. Drop the denominator of M and the 1/(8π) prefactor, use y⁻¹¹≤16, and bound the missed terms by

    2·50000·16·exp(33π)·5040²·cos(θ)⁻¹⁶ exp(−192θ)/(1−exp(−θ/4)) < 10⁻³⁰.

The unit-mode check in [verify.py](verify.py) recomputes K*(2π) by both routes for both orders. Removing π^(−it) fails by >0.1. This check records a missing Fourier phase corrected in the constructor before the first solve. The acquisition also evaluates phases directly to avoid repeated interval multiplication.

## The source and point error contracts

The source in [gas.py](gas.py) computes T on a representative finite midpoint gas through ρ=22. The center of each packet is that frequency sum. The proof never substitutes a spatial wave value at the center. The uncertainty in the chart is **coherent across frequencies**. It is one coefficient per mode. For its cost, move to G by the quadrature bound. Bound each retained coefficient radius times |K*| at R₀, then the whole coefficient times the additional spectral error. Use the shell tail from 22 (overcounting equality). The panel pays two quadrature allowances and the weighted sum of the independent point errors. This encloses both the ideal G at the actual R and the noisy filtered observations at R₀. It does not identify the midpoint tape with a realization of the infinite series.

For 0<α<π/2 shift the two-sided K integral to imaginary height π/2−α. With t=x sin α, throughout the spectral box,

    |K*| ≤ exp(66α−t) √(π/(2t)),
    |∂R K*| ≤ exp(66α−t) (α√(π/(2t)) + 1/t).

Indeed the derivative brings down α plus an imaginary integration coordinate. Bound cosh v by 1+v²/2 and integrate its absolute first moment. Multiply the second bound by 10⁻¹⁰. For small arguments also bound the first directly using 512-bit balls. For a shell tail from l use α=0.95, t=2πy sin α, first bound

    2600(l+1)^(n+2) y^(n+1) exp(66α−lt) √(π/(2lt))

and ratio ((l+2)/(l+1))^(n+2) exp(−t). For l≥22 the terms decrease in y≥0.8 so the fixed remainder can use 0.8.

[verify.py](verify.py) also prices a user with **only point observations**. Around measured T, allow 10⁻²⁵, the absolute filter weights times 10⁻²⁴, two tails for changing R, and the spectral derivative at each retained mode with universal coefficient cap 650ρ. No chart is needed to evaluate that fee. For the test over all possible observations, widen the simulator packet by twice this fee. Any G compatible with a point transcript from the stated source lies inside that wider box by the triangle inequality. This is an outer certificate over a collection of possible transcripts, not a claim to have acquired a single exact gas tape. An observer could intersect the parity inequalities on its actual transcript. The simulation gives bounds for every such feasible solution. The orientation convention remains supplied.

## Two arithmetic checks on the same rows

[read.py](read.py) forms the parity matrix A and right side b in balls. It applies the transpose of the midpoint design, checks the resulting determinant excludes zero, solves, then verifies every original residual encloses zero. This is a necessary consistency check. True feasibility follows from the supplied wave. The direct interval elimination gives loose boxes.

The separate checker rebuilds the real equations in exact rational arithmetic on **wider** boxes. Let A,b denote centers, E,e the entrywise error radii including the omitted high powers. Set C=(AᵀA)⁻¹Aᵀ. Verify CA=I, put x=Cb and T=|C|E. For any feasible z,

    |z−x| ≤ |C|(e+E|x|)+T|z−x|.

Check every row sum of T is <1 and (I−T)⁻¹ is nonnegative. Left multiplication gives the componentwise enclosure. This avoids repeatedly counting dependent pivots. The post-test [joint calculation](joint.py) takes radial sums and angular differences from these same boxes and subtracts the lower product using (sum²−difference²)/4. No weights are fitted to labels. The [grade](grade.py) alone opens the transport labels, checks hashes, interval containment, wrong-branch exclusions, swaps, determinants and gaps. The first report and both subsequent deductions remain separate.

## Replay

From this directory with python-flint 0.9.0, using one numerical thread,

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in read verify joint grade; do
      taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

The prior chart files and spectral inclusion are dependencies. Checks were run locally. The delegate skill could not obtain a managed Scratch allocation for this automatic turn, so no separate OpenCode review ran. No proof assistant checked this argument.

Carrier: software_orbit
Geometry: Mellin sampling and a linear perturbation certificate
Tape-native loop: bound the transforms, verify parity and grade sealed boxes
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
Hardware dependency: none
