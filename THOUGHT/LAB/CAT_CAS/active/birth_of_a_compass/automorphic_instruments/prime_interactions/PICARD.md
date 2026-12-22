# A finite set of prime norm deletions cannot hide a whole Picard wave

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gaussian.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test whether a prime norm deletion can erase a Picard wave
OFF-FRAME: full Gaussian level one, all retained spatial Fourier modes, no angular folding

Research-Gate: diagnostic mathematical proof. Arithmetic check with a recorded failed converse. No optimization.

**Claim.** Take two smooth scalar cusp waves invariant under Γ = PSL₂(ℤ[i]) on hyperbolic upper half-space. For each horizontal Fourier mode μ∈ℤ[i], retain its **entire coefficient function of height** if the norm |μ|² is coprime to a prescribed finite product of rational primes. Discard the others. If the retained functions agree, the waves agree. They need not have the same spectral parameter. At a common known spectral parameter, agreement of all retained Fourier amplitudes suffices.

This applies to the periodic odd reflection class in the [occupied chamber](../picard_occupancy/OCCUPANCY.md). Integer translations and inversion S generate Γ by Gaussian Euclidean reduction. The odd sign under reflection in the sphere and the odd sign under reflection in the vertical plane cancel in S. See [Hartnoll and Yang, equations 52–54](https://arxiv.org/pdf/2507.08788#page=14). The full-level hypothesis is essential to the argument. The finite-area modular proof in [FRICKE.md](FRICKE.md) suggested the stabilizer test.

## 1. What deleting a split prime really does

Write characters as exp(2πi Re(μz)), relabeling the imaginary frequency if necessary. For each distinct Gaussian prime π over a deleted rational prime, use T_{1/π}, horizontal translation by 1/π. If π divides μ, the translation difference T_{1/π}−I kills that character. For each norm divisible by a deleted prime, some such π divides μ by factorization in ℤ[i]. Hence for the difference h of the two waves

    Π_π (T_{1/π} − I) h = 0.

Convergence causes no issue. At each fixed height, all Fourier coefficients of the translated difference vanish. For a split prime, such as 5, the erased set is a union of two lines modulo 5. It does not imply one common fractional period. The product of differences is the important replacement.

## 2. A stabilizer test for scalar functions

Let g be a smooth nonconstant function invariant under the principal congruence subgroup Γ(B²), B a nonzero Gaussian integer. Its stabilizer in PSL₂(ℂ) is discrete. Here is a direct argument.

If distinct stabilizers approach the identity, lift them near I, subtract I, divide by the real norm of the difference and pass to a subsequence. This gives a nonzero traceless complex matrix X=[[a,b],[c,−a]] whose infinitesimal action annihilates g everywhere by smoothness. The space of such matrices is real-linear and closed under conjugation by stabilizers. If c=0, conjugation by lower unipotents with entries t in B²ℤ[i] gives lower entry c+2ta−t²b. Some choice makes it nonzero. Now conjugate by upper translations of entries t, −t and subtract twice the original. The result is purely upper triangular with entry −2t²c. Taking t=B² and t=(1+i)B² gives two real-independent directions. Thus g is invariant under every horizontal translation. It depends only on height. A lower unipotent with entry B² takes height y to

    y / ( |B²z + 1|² + |B²|² y² ).

As z varies the resulting intervals of heights from any two starting heights overlap. Thus g is constant, a contradiction.

Γ(B²) has finite index in Γ by reduction modulo B², and Γ has finite covolume (also seen by the finitely many reflected billiard chambers, each of finite volume). It therefore has finite index in the discrete stabilizer by comparing volumes of copies of a small ball with disjoint translates. Consequently some positive power of every stabilizing matrix belongs to Γ(B²) up to sign. Its trace lies in ℤ[i]. The trace of the m-th power of a determinant-one matrix is a monic integer polynomial of degree m in the trace for m≥1, by Cayley–Hamilton. A trace in ℚ(i) must then belong to ℤ[i] since Gaussian integers are integrally closed.

**A forbidden period.** If π does not divide B, g cannot be invariant under translation by 1/π. Multiplying that translation by the lower unipotent with entry B² would give a stabilizer with trace 2+B²/π outside ℤ[i].

## 3. Undo the differences

Choose any ordering π₁,…,π_m without associates. Write h_j for the result after j differences, with h₀=h. Suppose h_{j+1}=0 and B=π₁⋯π_j, including B=1 for j=0. Then h_j is invariant under T_{1/π_{j+1}}. It is a linear combination of translates of h with parameters in B⁻¹ℤ[i]. Every such translate is invariant under Γ(B²). Indeed conjugating a matrix congruent to I modulo B² by a translation with denominator B introduces at most two powers of B in the denominators of its difference from I, leaving an integral matrix. The forbidden period forces h_j constant. It tends to zero at the cusp, so h_j=0. Descend to h₀.

This proves injectivity for **any finite set** of rational primes at once, including ramified, inert and split primes. The mechanism also works for any erased union covered by those Gaussian divisibility sets. The cuspidal assumption removes the constant ambiguity.

## 4. Checks and limits

[Arithmetic audit](gaussian.py) tested all 65,796 residue pairs over the 25 rational primes through 97. It checks exact support, split counts and denominator obstructions. The initial audit demanded the converse of the character implication. It failed at 3. For μ=i a horizontal translation by 1/3 fixes the character, although 3 does not divide μ. The proof uses only the forward implication. The corrected audit requires this counterexample for every inert prime. This finite check does not verify the Lie or volume argument. The proof is not Lean-certified or independently reviewed.

The information here is an infinite set of individually resolved spatial modes. A fixed finite-dimensional subspace has some finite separating subcollection by finite rank, but this proof gives no useful cutoff or conditioning estimate. Neither a single height at an unknown Bessel zero nor an angular sum at one frequency supplies the required data. In particular [Study 302](../picard_gas302/STUDY302.md) measures a different projection. The remaining possible loss is already present before measurement noise if a shell sum erases directions. The next question is whether the legal angular functionals still separate the automorphic space after prime erasure. A single occupied one-dimensional window cannot demonstrate multi-wave separation.

Carrier: software_orbit
Geometry: Gaussian Fourier support, fractional translations and inversion
Tape-native loop: factor the deleted supports, derive the trace obstruction, test the arithmetic converse
Repro: bash replay.sh
Hardware dependency: none
