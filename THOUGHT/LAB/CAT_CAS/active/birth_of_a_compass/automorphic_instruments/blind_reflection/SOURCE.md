# Constructing the gas without the missing Euler coefficients

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale

Research-Gate: diagnostic derivation for the [blind reflection test](REPORT.md).

## Two eigenbasis calculations

Use f(z)=Σ aₙ nʳ exp(2πinz) with r=(k−1)/2. At k=28 and 30 write G=E₄ and E₆ respectively. The two forms A=GΔE₆² and B=GΔ² span the cusp space. They start with q and q². This uses the level-one ring, the discriminant identity E₄³−E₆²=1728Δ and the Hecke action as in [Ribet and Stein, chapter 3](https://wstein.org/books/ribet-stein/main.pdf#page=35). In particular the cusp space is Δ times the full space of weight k−12, which has dimension two here.

For classical Fourier coefficients the image under Tₚ has coefficient f_{pn}+p^(k−1) f_{n/p} at n, with absent indices zero. For A+xB the first two coefficients determine the whole vector. [Emitter](emit.py) solves

    (A₃+xB₃)(A₂+x) = A₆+xB₆

for the T₃ eigenlines and checks simple irrational roots. The commuting Hecke operators preserve them. It builds Δ from the logarithmic derivative of the product. [Inference](infer.py) uses GΔE₄³ in place of A and the difference of Eisenstein powers for Δ. Writing λ for its classical q² coefficient, T₂ gives

    λ² = A₄ + (λ−A₂)B₄ + 2^(k−1).

Here A denotes the replacement basis vector. This independently chooses the line consistent with the measured local trace. The normalization with unit prime parameters gives |aₙ|≤τ(n)≤n, by the two local roots and multiplicativity. See [Lin and Sun, §3.1.1](https://arxiv.org/pdf/1912.09772#page=10) for the holomorphic coefficient bound and conventions.

## Continuation with a deleted prime

Project f to p-free indices by subtracting the mean over all translations a/p. At z=iy this leaves (1−1/p)f(iy) minus 1/p times the nonzero translations. Under inversion f(iy)=(i/y)^k f(i/y). At a nonzero residue choose a matrix with first column (a,p) and determinant one. The preimage of a/p+iy is −b/p+i/(p²y) with ab≡1 mod p. The automorphy factor is (i/(py))^k. Summing over the nonzero residues permutes the inverse residues.

Thus the dual wave at height 1/(p²y), after removing (i/(py))^k, has normalized coefficients

    bₙ = (1/p − [p divides n]) aₙ + (p−1) a_{n/p²}.

The second coefficient follows from p^k(1−1/p)(p²)^(−r)=p−1. Set h=2π/p and s=1/2+it. Split the Mellin integral at y=1/p, use the reciprocal height below it, and write Wₙ=n^(−s)Γ(s+r,hn). The masked base value is

    Σ ([p does not divide n] aₙ Wₙ + (−1)^(k/2) h^(2it) bₙ conj Wₙ) / Γ(s+r).

The computation uses the dual coefficients too, including deleted indices. This is how the source calculates the continuation. The observer receives only the final complex values. No local Euler factor is needed for this construction.

For a dilation polynomial C(s)=Σ_{j|D} cⱼ j^(1/2−s), the full source is C(s)L₀(s). Its p-depleted value is the masked base times the sum over p-free j. This follows by expanding on the right and continuing. The identity remains valid when p divides D, but the surviving polynomial can lose its reflection. The symmetry c_{D/j}=σcⱼ gives scale D and total sign (−1)^(k/2)σ. Spatially this is Σ cⱼ j^(k/2) f(jz).

## Tail and grade

For x≥k, 0<Re s<1, bound the upper incomplete gamma integral by 2 x^(k/2) exp(−x). Translate the integration variable and majorize the remaining power by exp(u/2). From the first omitted n, bound the numerator by

    2(p+2)n(hn)^(k/2) exp(−hn) / (1 − (1+1/n)^(k/2+1) exp(−h)).

[Emitter](emit.py) uses n=501, divides by the gamma modulus and includes the tail before multiplying by the surviving polynomial. It checks that the resulting complex ball fits the transmitted disk on a 10⁻²⁴ grid.

[Audit](audit.py) computes the complete base integral directly, splitting at 5/4 with reciprocal height 4/5, using both halves at general s and 1−s, cutoff 88. It then removes the local Euler factor by multiplying by 1−aₚp^(−s)+p^(−2s). The reader uses cutoff 80 and height 1 for its separate complete base calculation. The same translated gamma bound with the corresponding heights applies. The off-line value and its reflection are evaluated separately and checked with their completion factors. Spatial grading evaluates the Fourier series directly, inverting low heights to keep the new height above 0.70 and using a geometric upper tail with exponent k/2+1. The prediction instead evaluates the elliptic invariants and modular discriminant. Both sides assume the modular laws of the chosen test family.

## Inverting the copy polynomial

Given a prime outside D, divide by the nonzero masked base and rotate by exp(it log √D). Remove the known endpoint terms. Each remaining pair contributes twice its coefficient times cos(t log(√D/j)) for positive reflection or i sin(t log(√D/j)) for negative. A positive middle contributes its real coefficient once. Zero at a negative middle is forced. For m unknowns, use t=(l+1/2)π/log D with l from 0 to m−1. Writing θ=π log(√D/j)/log D, the evaluation functions are cos((l+1/2)θ) or sin((l+1/2)θ). Divide out cos(θ/2) or sin(θ/2) respectively. The resulting polynomials in cos θ have consecutive degrees by the angle recurrence. Their nodes are distinct, and no zero sine factor is used. Invertibility in exact arithmetic does not ensure conditioning. The [separate diameter calculation](LAW.md) quantifies that distinction.

Carrier: software_orbit
Geometry: reflection constraints at primes not dividing a candidate scale
Tape-native loop: ask a mask, eliminate illegal scales, read one selected local factor, reconstruct and challenge
Repro: bash replay.sh
Hardware dependency: none
