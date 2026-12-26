# From inverse pairs to a finite test for an infinite product

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model

Research-Gate: diagnostic theory. The two subgroup criterion and the finite converse are post-score arguments. No optimization.

## What the spatial experiment supplies

Let −D be a negative fundamental discriminant with D prime, D>3, D ≡ 3 mod 4. Let G be its ideal class group. We use the [classical correspondence between quadratic forms and ideals](https://math.mit.edu/classes/18.783/2023/LectureNotes21.pdf#page=11) and unique factorization of nonzero ideals. A form (a,b,c) gives the ideal with basis a and (b+√−D)/2, with norm divided by a. Inverting its class changes the sign of b. For a reduced form with a≤c and |b|≤a, the only possible self-inverse classes have b=0, |b|=a or a=c by uniqueness in the interior. Odd D excludes zero. Primality in D=a(4c−a) or D=(2a−|b|)(2a+|b|) leaves only the principal class under these reduction constraints. Thus h=|G| is odd and the bank of inverse pairs has m=(h+1)/2 addresses. The origin has weight one and all other orbits have weight two.

For a lattice ideal I, a vector z of normalized norm n yields the integral ideal (z)/I of norm n. Conversely each such ideal of inverse class determines z up to the two units. Thus r_x(n), the number of vectors modulo ± at that norm, counts ideals in either chosen representative of x. An index-p sublattice on which every norm is divisible by p equals I times a prime ideal above p of norm p. Indeed such products give distinct isotropic lines modulo p, exhausting the zero, one or two lines according to splitting. This also holds at 2 by checking the binary quadratic polynomial modulo 2. A ramified prime has class of order dividing two and acts trivially here.

Write [x] for an inverse pair. For a split p, the two neighbors are [x+g] and [x−g], counting repeats. If g≠0 they coincide only at x=0, since there is no two-torsion. This recovers the origin. Balance of row multiplicities checks the weight convention. The origin, weights and odd folded model are distinct resources. The reader was given the last one.

## How to recover a wave

Restrict the ordinary character transform on G to functions unchanged by inversion. Its basis is f_j(x)=Re χ_j(x), one character per inverse pair of characters. The split action has eigenvalue 2f_j(g). Inert and ramified actions have eigenvalue 0 and 1 respectively. Weighted squared norms are h for the constant and h/2 otherwise by character orthogonality. A numerical symmetric combination proposes modes. We fix f_j(0)=1, express cosines as folded integer phases modulo h, and check at every edge that the endpoint phases are exactly the folded sum and difference, in either order. Distinct joint signatures and m vectors prove completeness, since different tuples of eigenvalues of self-adjoint operators imply orthogonality. The rounding step has no authority to resolve a collision.

A single observed row at x fixes the eigenvalue of any commuting operator when the joint spectrum is simple. Divide the sum of f_j over its endpoints by f_j(x). No odd-order root of unity has zero real part. All rows then follow by changing basis back. The reader uses discrete phases to avoid ill-conditioned numerical division. Even given degree two, dropping the whole row leaves m choices among the abstract folded translations, distinct already at the origin. [Examples](rigidity.json) retain two realized choices per system. This is an obstruction under commutation and the folded law alone. If D, p and the address correspondence are known, independent arithmetic can supply more information.

## When does reach fail to give identity?

Let S be the directions seen at split primes. All addresses are reachable from zero iff S generates G. The stronger condition for distinguishing *every* folded character is

**There are no two proper subgroups whose union covers S.**

For if two characters χ and ψ distinct even up to inversion give the same real part on S, at each direction their values coincide or are mutual inverses. Consequently S lies in the union of the kernels of χ/ψ and χψ, both proper. Conversely choose nontrivial characters α and β annihilating the first and second subgroups respectively. Such characters exist on each nontrivial finite abelian quotient. Squaring is bijective on the odd dual group. Set χ²=αβ and ψ²=β/α. Then χ/ψ=α and χψ=β. Their traces agree everywhere on S and the characters are distinct modulo inversion. This also handles a single proper subgroup by repetition. Equivalently, every partition of S must have at least one generating side. The criterion uses odd order in the converse.

[The checker](obstruction.py) represents a character by the set of probes where its phase is nonzero. Generation fails iff some nontrivial character has empty support. Separation fails iff some two nontrivial supports are disjoint. The checker compares this with the actual distinct phase tuples at every split prefix through 97 and separately at 101–131. Powers of those same primes and any products supported on them remain functions of their single-prime readings by the Euler recurrence. A prime in a new direction can detect their relative sign.

For D=12451, thirteen reduced inverse pairs give h=25. The elements (7+√−12451)/2 and 66+√−12451 have norms 5⁵ and 7⁵ and are not divisible by 5 and 7 respectively in the integer ring. The corresponding ideal classes have order five, since the fifth powers are principal and the norms 5 and 7 cannot be principal. Nor can the second class be any of the powers 0, ±1, ±2 of the first. A principal norm 7·5^j for j=0,1,2 would then exist. Each is nonsquare below D/4, where the norm formula permits only squares. Hence G is C₅ × C₅. With only those two axes, both signs can flip independently. Four pairs differ by just one sign after simultaneous reflection is factored out. At 11 the nonzero components in both directions couple them. In particular wave IDs 1 and 3 have folded labels (1,1,1) and (1,1,0) in fifths at 5,7,11. For D=4027 the same norm proof uses (69+√−4027)/2 and (125+√−4027)/2 at 13³ and 17³. The cyclic example at D=220919 shows noncyclicity is unnecessary.

## Which linear combinations have an Euler product?

The modes have coefficients λ_j(n)=Σ_x w_x f_j(x) r_x(n). This is the sum of χ_j over ideals of norm n, so the series has an Euler product for Re s>1. Its p-factor has denominator 1−λ_j(p)z+ε_p z² at z=p^(−s), where ε_p is the neighbor count minus one. This follows by multiplying the two conjugate factors in the split case, or using the single factor of norm p² or p in the inert or ramified case. The recurrence was supplied. The modes and weights used to evaluate it were inferred.

Here is a finite converse. Fix a separating set of primes S. For each p in S choose m indices n including 1, coprime to p, so that the matrix of shell counts r_x(n) is invertible. Suppose a sequence in this theta span has a(1)=1 and passes a(pn)=a(p)a(n) on those indices only. Write a=Σ_j c_j λ_j. For each p we have

    Σ_j c_j (λ_j(p) − a(p)) λ_j(n) = 0    for every selected n.

The matrix λ_j(n) is invertible by the shell minor and the weighted character basis. Thus every surviving mode must give the same reading a(p) across all of S. Separation forces one mode, and normalization makes its coefficient one. This excludes even arbitrary complex mixtures. It proves an infinite identity for sequences in the stated space with exact readings. It gives no robustness bound for approximate data or guarantee for unrestricted sequences.

[The certificate](rigidity.json) lists every n. A nonzero determinant modulo 1009 proves an integer minor nonsingular. [Independent enumeration](products.py) computes its integer determinant again and verifies the stronger vector equality r(pn)=A_p r(n) in the entire bank. Left multiplication by the weighted mode gives the required identity. The n=1 checks are tautological for normalized candidate sequences. For D=12451 the remaining 3×12 checks suffice, with no minimality claim. A mixture of modes 1 and 3 passes even infinitely many such checks at 5 and 7 alone. Any nontrivial normalized mixture of that pair fails at least one at 11.

There is a second proof without shell minors. Two disjoint prime blocks each separate all modes in each system. Distinct finite tuples let polynomials interpolate every mode indicator. By the monic recurrence, powers of a prime reading lie in the span of readings at that prime's powers. Thus each block independently realizes all indicators by linear combinations of coefficient evaluations supported on that block. Coprime multiplicativity applied across the blocks makes the weighted average of two indicators factor. Taking the same indicator on both sides gives c_j²=c_j. Their sum is one. This argument can involve much larger indices than the spatial certificate.

## Critical-line comparison

Set α=2π/√D. Each theta series of the normalized binary norm satisfies θ(t)=t⁻¹θ(1/t) by [lattice Poisson summation](../local_global/LAW.md). The determinant-one planar lattice is a rotation of its dual. For the half-counts, completing the Mellin integral gives α^(−s)Γ(s)L_j(s). At split T, sum over n≥1 with weights λ_j(n) the terms

    (αn)^(−s) Γ(s,αnT) + (αn)^(s−1) Γ(1−s,αn/T).

Add h/2 times T^(s−1)/(s−1)−T^s/s for the constant character only, since all other weighted sums vanish. The completion is unchanged under s ↔ 1−s. On Re s=1/2 use |λ_j(n)|≤τ(n)≤n. For x=αn the two absolute integral tails are bounded by (T^(−1/2)e^(−xT)+√T e^(−x/T))/x. For T=1 or 9/8 and x≥54 this is at most 2e^(−x/T)/x. All omitted terms have x≥54. Summing the geometric bound after N gives

    2 exp(−α(N+1)/T) / (α (1−exp(−α/T))).

The gas calculation uses T=1 and s=1/2+1.25i. The shell calculation uses T=9/8 and 1−s, then compares after the same uncompletion at s. The two methods share the transformation law and special function library. Agreement tests arithmetic and normalization under that law. It cannot establish the law independently.

[FormalGen](kernel.json) verifies three [Lean polynomial lemmas](Algebra.lean) concerning equal traces, a common row and simultaneous support. The group, class correspondence, matrix, and analytic arguments above are mathematical proofs outside that kernel check.

Carrier: software_orbit
Geometry: common Fourier modes of commuting correspondences on inverse pairs
Tape-native loop: fold spatial sublattices, infer discrete phases, extend one row, predict, compare with actual shells
Repro: bash replay.sh
Hardware dependency: none
