# How the certificates work

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet

Research-Gate: diagnostic mathematical verification. No optimization.

## What the reader sees

[emit.py](emit.py) uses continued-fraction paths from [trace return](../trace_return/paths.py) on the negative conjugation sector. These weight-two spaces at prime level have no lower-level contribution. For each level N choose H=T₃, falling back to T₃+T₅ if the characteristic polynomial has a repeated root. No further fallback was needed. Only odd primes p≠N up to 971 are passed to the image routine. The guard rejects any other input. These are exact joint traces, a much stronger sensor than samples of a single unknown function.

For dimension d, issue 2d traces of Hʲ starting at j=0 and d traces of HʲTₚ per visible prime. The Hankel Gram matrix Gᵢⱼ=tr(H^(i+j)) is invertible in each case. This certifies simple spectrum because the simultaneous eigenvalues are real and the basis 1,H,…,H^(d−1) has d members. Solve for Hᵈ with G and isolate every real root by rational endpoint signs. A column v of joint traces gives the polynomial G⁻¹v representing its operator. Evaluate at all d roots. This reconstructs the visible packet up to permutation of the rows. Prime 3 alone suffices to label the rows on six levels once its spectrum is calibrated.

[read.py](read.py) uses exact rationals and 540-bit Arb arithmetic. It imports common units and file guards. It receives the level and sensor definition. The audit hook on ordinary opens limits input to the packet after imports. It is a reproducibility check, not hostile isolation. All stages use one checkout. Local manifests attest content and have no external time authority.

## The finite symmetry test

Fix one eigenline. Fill the odd prefix through 971 twice, with a_N=±1, using multiplication and the prime-power recurrence away from N. For each completion try both ε. At j=1,…,5 evaluate the Taylor coefficients in u of D(exp(u)/j) at zero. If J has sign ε, every order h with (−1)^h≠ε must vanish. Stack the first six such orders against the five candidate scales.

For X=cn/j write the hth coefficient of exp(u−X exp(u)) as exp(−X) Bₕ(X)/h!. Then B₀=1 and Bₕ₊₁=(1−X)Bₕ+XBₕ′. For each omitted n use |aₙ|≤d(n)√n≤2n, even for the alternative level sign. For each degree l≤h use the first omitted term with absolute polynomial coefficients and a geometric ratio at most

    exp(−c/j) · (973/972)^(h+1).

A five-row minor separated from zero rejects a nonzero solution. Otherwise solve an invertible four-row minor in the last four columns with leading coefficient one. Check all six equations for interval consistency. A true inverse-scale filter exists by [the reflection proof](LAW.md), so at least one case must remain. Across 110 lines there was exactly one surviving pair of signs per line. It always had a pivot in the last four columns and scalar reflection alone always failed. Conditional on the template, this is a finite uniqueness certificate. An interval containing zero alone could not prove existence.

The inferred coefficients at j=3,5 each contain zero and at j=4 contain 1/2. To convert the four operator predictions T₂,T₄,U_N and the reflection sign to exact matrices, take traces against a spanning set of bounded prime insertions plus the identity. Each trace interval contains one integer. Integrality follows from preservation of the integral Hecke lattice. Solve the rational Gram system and convert to traces against Hʲ. This avoids rounding huge spectral powers. The direct check uses both [determinant paths](../trace_return/paths.py) and [Merel images](../trace_return/winding.py) on the opposite sector, subtracting the one-dimensional boundary. Fricke and U_N agree with the predicted signs independently. For the sharp prefix test the functions tr(W Tₙ) with W a rational polynomial in H are coefficients of legitimate mixtures. The saved [witnesses](prefix.json) vanish on all earlier odd indices and give one at 2.

## Central and complex checks

Use s in arithmetic normalization and c=2π/√N. The Mellin integral M(s) of the scaled wave is Γ(s)c^(−s)L(s). Split at t=1 for the prediction. The independent central check splits at 5/4 with dual point 4/5. At the center L(1) is a sum of aₙ/n times the two exponentials with sign. For either split use 4q^(K+1)/(1−q) where q is the slower exponential ratio. Opposite winding rank on powers of H tests nonvanishing by the [earlier winding argument](../trace_return/CENTRAL.md).

At s=1+1.25i the contribution from t≥1 is the sum of aₙ Γ(s,cn)/(cn)^s. Add ε times its conjugate. For negative signs, L′(1)=2 Σ aₙ E₁(cn)/n by integration by parts. In [critical.py](critical.py) use K=144 and q=exp(−c). The absolute tail is at most 4q^145/(c(1−q)) for M on this line and 4q^145/(1−q) for L′(1), using E₁(x)≤exp(−x)/x with 145c>1. The map for mixtures solves the linear system whose rows are the first d odd coefficients on the eigenbasis.

## Uniform strip and quadrature bounds

Independently use the positive symbol presentation for the Fourier series in [mellin.py](mellin.py). For y=exp(u), let g(u)=F(y). At height b the completed value is the integral over real u of g(u) exp(ibu). For the derivative insert iu. For −1 signs the imaginary part of the derivative at b=0 times c gives L′(1). Reflection folds the negative half-line onto the positive side. These bounds hold for every 0≤b≤5/4.

* On the strip |Im u|≤0.8 use reflection for Re u<0. Put x=|Re u|, a=c cos(0.8). Bound |g| by 2 exp(x−a exp(x))/(1−exp(−a))². The additional multiplier is bounded by 6 exp(x) for either transform. Integration on both halves gives B=24 exp(−a)(1/a+1/a²)/(1−exp(−a))². Shifting the Fourier contour to either strip edge gives decay B exp(−0.8|ω|). Poisson summation bounds the step 1/16 error by 2B/(exp(2π·16·0.8)−1).
* Beyond u=5, sum the omitted samples from y=exp(81/16) using 24y² exp(−cy) for both halves and first ratio exp(2/16−cy(exp(1/16)−1)). For the retained nodes bound the Fourier remainder by 2·6·6·2·145 q^145/(1−146q/145). Here y exp(−cny) is decreasing for n≥145, y≥1. The first three factors cover both halves, mesh length and derivative. The total uniform absolute error bound stays below 10⁻¹⁹.
* [crossings.py](crossings.py) evaluates the same quadrature on the recovered side with interval sine and cosine on whole height boxes. Discard any box whose real coordinate (positive sign) or imaginary coordinate (negative sign) excludes zero. If the derivative excludes zero, monotonicity and endpoint signs count every crossing including the forced central root. Otherwise bisect. [confirm.py](confirm.py) uses fresh positive-sector spectral projectors and incomplete gamma kernels to check both ends of each bracket and the endpoint at 5/4. The smallest positive signed endpoint margin exceeds 3·10⁻¹¹. The same omitted-even control uses the upper integral and the same imposed sign. It is an intentionally wrong computation, not the L-function of the depleted series.

These are mathematical certificates conditional on the classical modular-symbol theory and trusted exact and ball implementations. Both routes use python-flint and the same functional equation convention. No formal verification of those implementations is claimed.

Carrier: software_orbit
Geometry: null directions of forbidden reflection derivatives in the reciprocal dilations
Tape-native loop: withhold every even coefficient and level multiple, recover a filter, grade against path operators
Repro: bash replay.sh
Hardware dependency: none
