# How much can one well chosen prime reveal?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation

Research-Gate: diagnostic post-test theorem. No optimization. The first 14 and the adaptive branch were added after the frozen 18-prime rank audit.

## Statement

Let the unknown be a nonzero complex holomorphic cusp form for SL₂(ℤ), with a single unknown even weight between 12 and 94 inclusive. A query names a rational prime p and receives its exact raw Fourier coefficient aₚ in the q expansion. The observer knows the family and can compute using exact scalars including equality. Count only oracle calls. All weights use the same linear observation convention, without normalization by weight.

The optimal deterministic worst-case costs for identifying the weight and form are **14 fixed queries** and **8 adaptive queries**. Seven fixed initial primes followed by a single selected prime suffice. This determines the whole infinite Fourier series and the completed L-function within the model. A general linear combination within one weight need not have an Euler product. Measurements of a different cost, noisy data, multiple simultaneous weights and supplied eigenform normalization change the problem.

## Finite rank steps

Use the [level-one basis and Hecke theory in Stein, chapter 2](https://wstein.org/msri06/refs/stein-book-on-modular-forms.pdf#page=36). The space has dimension d = floor(k/12) less one if k is 2 modulo 12. Ignore k=14. For a residual weight k−12d write 4a+6b with b in {0,1}. The d forms

    Δʲ E₆^(2(d−j)) E₄ᵃ E₆ᵇ    (1 ≤ j ≤ d)

start at distinct powers qʲ. These are bases by dimension. [minimum.py](minimum.py) checks full column rank over Q at the first fourteen primes for every pair of bases joined side by side. This includes all 820 pairs, so it works over C even for arbitrarily chosen mixtures. [adaptive.py](adaptive.py) checks that the first seven prime rows have rank d within each of the 41 spaces. Hence there is at most one candidate per weight after seven reads. At least the five dimension-seven spaces survive every nonzero seven-vector.

Two seven-dimensional spaces (88 and 94) force the fixed lower bound. Either the measurement map already has a kernel on one, or both images have dimension seven and meet nontrivially in thirteen or fewer coordinates. A kernel gives indistinguishable nonzero scalar multiples. [minimum.json](minimum.json) gives the actual integer witnesses for the first thirteen primes and the split at 43.

For the adaptive lower bound, reply zero to the first six questions, including questions chosen after earlier zero replies. There is still at least one nonzero line in each of these two spaces. The last question either kills one such line, or can be made to return 1 on both by rescaling. Even this path cannot be finished in seven questions.

## Why a simultaneous separator exists

Pairwise distinguishability alone does not supply a single measurement separating every pair at once. Here is an arithmetic sufficient condition.

Take all normalized eigenforms in this finite collection of spaces. At one good prime (here 2), take both roots of each polynomial

    X² − a₂(f) X + 2^(k−1).

No two roots in this list have ratio a root of unity. Distinct weights have different complex absolute values by [Deligne's bound and the determinant, Theorem 9 and Remark 10](https://ericstubley.github.io/cfwoof.pdf#page=9). For equal weight the following is a finite certificate.

* Form the integral polynomial F(X) = Xᵈ charpoly(T₂)(X + 2^(k−1)/X) of degree 2d ≤ 14. Use the first d coefficients for coordinates and a₂ₙ + 2^(k−1) aₙ/₂ with the latter term zero on odd n. This use of the standard formula belongs to the post-test proof.
* Any ratio has degree at most 196, so its possible torsion order m satisfies φ(m) ≤ 196. The elementary bound m ≤ 2φ(m)² follows by multiplying prime-power factors, with only 2 possibly contributing a factor above 1 to m/φ(m)². Take H the lcm of the 385 possible orders.
* Modulo 2⁶¹−1 each F is squarefree and 1, Xᴴ, ..., X^((2d−1)H) span the quotient by F. [adaptive.json](adaptive.json) records all nonzero determinants. These modular checks imply the discriminant and the integer change-of-basis determinant are nonzero in characteristic zero. Evaluating at the roots gives a Vandermonde matrix on their H-th powers. Thus even after raising to H all roots are distinct, ruling out every possible torsion ratio.

Now take any finite list of distinct candidates. For each pair its difference has a nonzero vector of coefficients in the union of eigenbases (including the weight labels). For algebraic coefficients keep the vector. For arbitrary complex coefficients, expand its finitely many entries in a basis of their span over the algebraic numbers. Keep any one nonzero vector of algebraic coordinates. A prime that makes this projected difference nonzero also separates the original pair, since all eigenvalues at primes are algebraic. This reduction is for existence only.

For each retained vector c consider the trace on the m-th power of Frobenius at 2,

    S_c(m) = Σ_f c_f (α_f^m + β_f^m).

There is an m making all the S_c nonzero at once. Indeed the group generated by all the roots is finitely generated abelian. Raise to a common power L killing its finite torsion subgroup, which may involve relations among many roots. H above is used only for pairs. The powered group is free abelian, and no two individual powered roots have collided. Each c therefore gives a nonzero Laurent polynomial in its group algebra. Their product is nonzero since this ring is a domain. Writing it as a sum of distinct group elements with nonzero coefficients and evaluating each element g at gⁿ cannot give zero for every positive n, by Vandermonde on distinct nonzero numbers. Use m = Ln for a successful n.

Finally take the associated [ℓ-adic representations](https://math.stanford.edu/~conrad/modseminar/pdf/L01.pdf#page=3) at any common auxiliary prime ℓ other than 2, with a common embedding of the algebraic numbers into the algebraic closure of Qℓ. They are continuous, unramified at 2, and their Frobenius traces at good primes give the eigenvalues. In the absolute Galois group all these finitely many trace differences are nonzero at the same lift of Frobenius at 2 raised to m. They remain nonzero on a neighborhood by continuity. Choose an open normal subgroup small enough that its corresponding coset lies in that neighborhood. All conjugates of this coset work since traces are conjugation invariant. [Chebotarev, Theorem 28.9](https://math.mit.edu/classes/18.785/2018fa/LectureNotes28.pdf#page=6) in the resulting finite quotient gives infinitely many rational primes with the required simultaneous separation. Discard the finitely many excluded primes.

Thus the observer can enumerate further primes, compute predictions from the remaining forms, and query the first with pairwise distinct answers. No Galois representation need be computed by the reader. This proof gives no practical index or precision estimate. In fact some finite universal menu exists. For each fixed subset of surviving weights the product of all pairwise prediction differences at a prime is a polynomial of fixed degree in the seven replies (extend each linear inverse off its image). These polynomials span a finite-dimensional space. A finite subset spanning it must contain a working separator whenever any prime works. Take the union over the finitely many possible subsets. Determining a small, stable menu remains open.

## What ran

[choose.py](choose.py) uses a bounded demonstration menu through 61. On the 50 real panel forms, 19 always worked. On both members of the constructed collision it skipped 19 through 41 and selected 43. The decision function receives only seven entries, while the offline harness has the whole row. This is a replay after the proof question arose, without a new generalization claim. The theorem uses exact matrix certificates plus the argument above. Lean does not check this theorem.

Carrier: software_orbit
Geometry: coprime tensor slices, polynomial interpolation and fixed-sign old copies
Tape-native loop: observe coprime indices, reconstruct action, request square calibration, predict powers, audit against spatial coefficients
Repro: bash replay.sh
Hardware dependency: none
