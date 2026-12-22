# The dimension lost in reflection

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes

Research-Gate: diagnostic theory and finite witnesses only. No policy optimization.

## Source and transport

Let q≥5 be odd. Work in the odd subspace on the residue classes, with coordinates 1≤a≤(q−1)/2. Assign negative indices the opposite sign. The spatial vector is

    Fₐ(y) = Σ_{n ≡ a mod q} n exp(−π n² y/q),     n ∈ ℤ, y>0.

All coordinates are linearly independent as functions of y. In any nonzero linear relation, the least positive index with nonzero coefficient contributes the unique slowest exponential. At y→∞ that term cannot cancel. Thus the vectors F(y) span the entire space.

Poisson summation on a+qℤ gives

    y^(−3/2) F(1/y) = S F(y),     Sₐᵦ = 2 sin(2πab/q) / √q.

Indeed for the Fourier convention exp(−2πiξx), multiplying the Gaussian at 1/y by x contributes −i qyξ to its transform. Evaluate at ξ=n/q, divide by q and pair opposite frequencies. Orthogonality of the finite exponentials gives S²=I and S is symmetric. The full vector conserves its Euclidean norm after scaling. The measured vector x=P F uses only units a, selected by P. Its normalized partner is b=P S F. Both ends are evaluated directly from the series in the sender.

Let m=φ(q)/2 and H=P S restricted to inputs supported on nonunits. The exact dimension of the span of all paired columns (x,b) is m+rank H, by projection onto x with kernel (0,im H). An unrestricted fixed linear prediction from x and d scalar linear replies cannot recover every b unless d≥rank H. Indeed at fixed x in this linear span one must distinguish every direction in im H. Reading independent coordinates of that space suffices. This is a lower bound for linear reconstruction on the span. With the modulus, the height and the equation supplied, direct summation can instead calculate everything. It is not a lower bound for arbitrary algorithms on a one-dimensional curve.

## Why this rank counts imprimitive characters

The odd Dirichlet characters extended by zero on nonunits form an orthogonal basis of the complexified unit space. For such a row χ the reflected coefficients are

    (χᵀ P S)ᵦ = (−i/√q) Σ_{a mod q} χ(a) exp(2πiab/q).

For unit b this is εχ conjugate(χ(b)), with εχ=−i τ(χ)/√q. For nonunit b put g=gcd(q,b). If χ is primitive, some unit congruent to 1 modulo q/g has character different from 1. Otherwise χ would factor through that smaller modulus by surjectivity of reduction. Multiplying the summation variable by this unit fixes the exponential, so the coefficient vanishes. Thus a primitive row annihilates H. Orthogonality gives |εχ|=1.

Conversely, suppose χ factors through q/p for a prime divisor p of q. If its Fourier transform vanished off units, averaging its translates by all multiples of q/p would give zero, since that average keeps only frequencies divisible by p. At residue 1 this sum is strictly positive. Each of the p terms equals either 1 or 0 and at least one is 1. This contradicts vanishing. Thus every imprimitive character leaks into nonunit coordinates. Moreover distinct characters give orthogonal leakage vectors. Their full transforms are orthogonal by unitarity, their unit projections by the unit formula. Subtract the two inner products. It follows that

    rank H = number of imprimitive odd characters modulo q.

Real and complex ranks agree. Equivalently if p₋(q) counts primitive odd characters, m=Σ_{e|q} p₋(e) by the unique inducing conductor. The [DLMF conventions for primitive and induced L-functions](https://dlmf.nist.gov/25.15) use the same zero extension. The count also follows directly by factoring the unit group into local prime-power groups and taking the least local exponent for each character. This result concerns the specified theta representation. An imprimitive character can have a functional equation with extra Euler corrections or at a different scale.

## From finite columns to every complex argument

Use m invertible anchor columns X and their normalized return Y. Put T=Y X⁻¹. On the remaining sampled pairs set R=b−Tx. Every residual lies in im H, since subtracting the matching combination of anchors leaves zero visible input. Choose d independent columns C of R and row selector E such that EC is invertible. Then

    V=C(EC)⁻¹,     B=T−VET,     b=Bx+VEb.

For d=0 use B=T. Once the sampled residual rank reaches the proven upper bound, the identity holds for all columns in the span. A character closes without replies exactly when χᵀV=0. Its action χᵀT then determines the phase from the coordinate at residue 1. A different exponent might look plausible on fewer readings. Here every alternative has a nonzero stacked 2m minor in each system. [proof.py](proof.py) checks all 112 lower minors with interval determinants on the original numbers, independently of the learner's residual cutoff. Nonzero determinants and the theoretical upper bound establish the rank. The cutoff alone could never establish exact zero.

Define Dₐ(s) as the signed Dirichlet series for positive n in classes a and −a and let

    Λₐ(s) = (q/π)^u Γ(u) Dₐ(s),       u=(s+1)/2.

The Mellin integral of F with measure y^u dy/y equals Λ first for Re s>1. Both ends decay exponentially by the exact vector identity. Substitution y↦1/y proves Λ(s)=SΛ(1−s) for all s. Therefore the same learned B and V apply between the two visible completed gas vectors. This is linear transfer to an infinite analytic family. In the character basis D becomes L(s,χ). The character-level law is Λχ(s)=εχ Λconjugate(χ)(1−s) for primitive χ. A scalar self-return generally loses the dual partner.

The blind high-half forecast uses U(s)=∫₁^∞ P F(y)y^u dy/y. Its positive-index terms are signed n t^(−u) Γ(u,t), where t=πn²/q. For a closed row the full completed prediction is χᵀ[U(s)+T U(1−s)]. For the other rows this expression deliberately omits the return correction. At the two test arguments and their complements 0<Re u<1. Each omitted term is bounded by exp(−πn²/q) q/(πn), summed geometrically from n=61. Independent gas input comes from signed Hurwitz zeta differences q^(−s)[ζ(s,a/q)−ζ(s,1−a/q)] and completion. The character reference uses FLINT Dirichlet L evaluation. All numerical paths share the underlying ball library.

## Limits and controls

At the smallest sampled height 4/11 or greater the spatial series past n=210 costs at most 211 exp(−211²πy/q) / [1−2 exp(−421πy/q)]. The program checks this for each actual sample. The first two high-cusp rates determine the modulus and labels by a numerical rounding heuristic. They are checked against the key afterward. FormalGen verifies the [linear extension and separation lemmas](Transfer.lean) over an abstract generated space. The Poisson formula, rank theorem and interval routines are outside those Lean statements.

Carrier: software_orbit
Geometry: row dependencies between two observed patches of an odd theta vector
Tape-native loop: sample, infer missing directions, commit requests, check reflected gas and roots
Repro: bash replay.sh
Hardware dependency: none
