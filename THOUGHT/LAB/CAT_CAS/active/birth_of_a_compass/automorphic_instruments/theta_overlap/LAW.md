# A common wave and a relative scale

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments

Research-Gate: diagnostic mathematical argument with finite certificates. No optimization.

## A test of the two-observer question

Let q and r be odd moduli. A takes some coordinates of the odd residue theta wave at q and forms Mellin integrals at s. B takes some signed completed Dirichlet coordinates at r evaluated at 1−s. Both are in the normalization of the [odd theta experiment](../theta_return/LAW.md). In particular

    F_q(y)ⱼ = Σ_{n ≡ j mod q} n exp(−π n² y/q),   n ∈ ℤ
    Λ_q(s) = ∫₀^∞ F_q(y)y^((s+1)/2) dy/y
    Λ_q(1−s) = S_q Λ_q(s),   (S_q)ᵢⱼ = 2 sin(2πij/q)/√q.

Indices run from 1 to (q−1)/2. S is real symmetric and orthogonal. Coefficient vectors use the Euclidean metric on these representatives, one per sign pair. Extend them to odd periodic functions on integers, zero on all missing coordinates. We ask which fixed linear combinations α,β give identical functions of s. The answer includes unrelated levels.

## Intersection theorem

A nonzero common response requires r/q to be a rational square. Write q=h a² and r=h b² with a,b positive and coprime. Let Lₐ map an odd h-periodic vector v to the q-vector supported on multiples of a, with value v(j) at aj. Define Lᵦ similarly at r. All common responses, and only those, have the form

    α = Lₐ v / a,         β = Lᵦ S_h v / b,

subject to the two support restrictions. The common response is vᵀΛ_h(s). For h=1 the space is zero.

**Proof.** Put γ=S_r β to bring both functions to s. Equality of the Mellin transforms implies equality of the two spatial functions by Fourier uniqueness in log height. Both ends decay exponentially after the reciprocal change of height. Equivalently, expand on Re s>1 and use uniqueness of Dirichlet series. Distinct positive exponents are separated by multiplying out the least exponential and letting y tend to infinity. A term can be shared only if n²/q=m²/r. If a shared term exists, the reduced fraction m/n=b/a forces the stated modulus decomposition. All shared indices are then n=aj and m=bj. Equality gives

    a α(aj) = b γ(bj) = v(j).

The function v has both periods ha and hb and therefore period h. Conversely the support and coefficients give identical sums. The finite transform intertwines the lifts, S_q Lₐ=Lₐ S_h. In the full odd exponential sum, group indices as a(j+th) with 0≤t<a. Summing over t gives zero except at output indices divisible by a. There the factor a cancels the extra a in √q. This proves the intertwining and the assertion for β.

Each representative has a copies up to sign in Lₐ. Consequently LₐᵀLₐ=a I. For any basis of matched responses, if X and Y are its two row matrices,

    a XXᵀ = b YYᵀ,        r/q = (‖α‖² / ‖β‖²)².

The second formula holds for every nonzero matched pair. This identifies a relative modulus even from one direction. The conclusion requires calibrated amplitudes. If the B readings are multiplied by an unknown gain c, the inferred ratio changes by c⁴. If there is no shared direction the ratio cannot be read by this procedure. [Scale.lean](Scale.lean) checks the final scalar manipulations and additive cancellation only.

## What the masks do

Use d=5,7,11 and q=9d with A seeing the multiples of 3. Different d have different square classes, ruling out overlap immediately. For the same d:

* At r=d or r=25d, A admits all L₃ v. B admits Lᵦ S_d v just when the first coordinate of S_d v is zero. The shared dimension is (d−3)/2. Both gas instruments identify exactly the same A combinations. Their coefficient norms differ.
* At r=q, B sees d times three of the four nonzero signed indices modulo 9. S_q β is periodic modulo 9. It must vanish off multiples of 3. The only allowed odd pattern modulo 9 is supported on ±3, so the dimension is at most one. Applying the inverse sine transform gives coefficients proportional to (1,−1,0,1) in the order d,2d,3d,4d. Thus the set {1,2,4} realizes one direction and {1,2,3} realizes none. The first two readings alone cannot decide which of these two third ports will be connected.
* That same-level pattern is orthogonal to the common A space of the other two levels. At index 3j the former is an odd pattern modulo 3, the latter a pattern modulo d. Over one period 3d the inner product vanishes by coprimality and zero mean. The signed representative inner product is half the full one. Thus across the three spatial systems the 17 pairwise directions span 10 independent spatial combinations.

### Why the active challenge works

For the two possible third ports, everything in the prefix is literally identical. Form the matrix of A rows and the first two B rows, evaluated on the common spectral grid. Complete pivoting selects a square block and one more column. Solve a linear system to produce a unit vector w in the right nullspace and round to 80 decimal places. The signed response of channel 4 to w must vanish in exact arithmetic, because its entire row is a linear combination of the prefix by the pattern above. Channel 3 is independent as a function. A particular finite w might still miss it. The observed intervals exclude that failure for the three tests. New access means asking for a linear functional of a previously unavailable channel. No transformation of the prefix alone distinguishes the two worlds.

## Exact dimension from finite evidence

Real and imaginary parts of a function at the 24 training arguments give 48 columns. Stack the two observers' rows. A common response gives a left relation. If the predicted intersection has dimension k and the two widths are m,n, the rank is at most m+n−k. For every pair [audit.py](audit.py) verifies a nonzero interval determinant of that size on the original sampled values. Hence every exact relation on this grid extends to all s. Individual channel independence follows by the same least-exponent argument. Recovering one observer linearly from the other over this joint span needs n−k or m−k extra scalar coordinates respectively. This is a linear statement, with no lower bound on arbitrary inference given the formulas.

The reader uses no sine matrix. It computes a relation basis by solving for the dependent rows after complete pivoting. It checks proportional Gram matrices before predicting a scale. For each nonempty pair the auditor separately applies the true S_r on all coordinates, checks the lift pattern on the full periods, checks all coefficients of v, and verifies the ratio. Arithmetic comparison tolerance is 10⁻²². Minor nonvanishing and dimension theory, rather than a small numerical residual, justify the exact identities.

## Why the wrong argument sometimes works

This analysis followed the score. A combination at B is unchanged when the argument is switched exactly when S_r β=β. On the smaller levels this amounts to S_d v=v with v₁=0. The positive eigenspace of S_d has dimension (d div 2 + trace S_d)/2 since it is an involution. The trace is an integer enclosed independently in [symmetry.py](symmetry.py). For d=5,7,11 the positive dimensions are 1,2,3. Imposing v₁=0 removes one dimension because the first diagonal entry of (I+S_d)/2 is positive. At the same level the pattern supported at d,2d,4d cannot equal its transform supported on multiples of three. There are six neutral directions counted across pairs, three after deduplication. The imaginary parts of the training responses give the same neutral dimensions by interval rank. On the critical line the two arguments are conjugates.

Only one vector of the selected bases is itself neutral. At (99,275) the first three free coordinates of the fourth relation vanish. Reading the saved pivots on the two smaller lifts gives indices A6, A12, B27 modulo 11. On the positive eigenspace these reduce up to sign to v₅,v₁,v₅. The gas mask already imposes v₁=0. Therefore a nonzero positive eigenvector exists with all three free coordinates zero, since at most two independent equations were imposed on a space of dimension three. The remaining free coordinate fixes that line. All other selected rows have a nonzero coefficient discrepancy under reflection. The three apparent false passes are repeated evaluations of this one exact identity.

Carrier: software_orbit
Geometry: intersection of two restricted Mellin spans and transfer of coefficient norms
Tape-native loop: select witness from visible readings, open one return, recover relations, check fresh values
Repro: bash replay.sh
Hardware dependency: none
