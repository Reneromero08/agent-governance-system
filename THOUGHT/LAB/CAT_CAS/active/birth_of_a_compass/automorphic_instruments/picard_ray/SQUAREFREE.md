# Why the residue reconstruction composes

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access

Research-Gate: diagnostic post-test theorem and exact matrix checks. Only the single-prime case has spatial readouts.

**Claim.** For a full-level scalar Picard cusp wave, one invertible Fourier class modulo any nonunit squarefree Gaussian integer determines the whole wave. The class must be known, with complex phase preserved. This extends the [single-prime argument](PICARD.md). It uses neither a Hecke recurrence nor knowledge that a given Laplace eigenvalue is simple.

A subtlety is that after one restriction the wave need not be invariant under every modular transformation. Reusing the same inversion without checking its action on the other restrictions could corrupt the data. This is a mathematical example of [the conditions for reusing an observation](../../../../../_refactor/handoffs/COMPASS-20261222091208.md).

## A reversal that leaves the other filters usable

Fix one Gaussian prime b, q=|b|². Let c be the product of the other primes. Let F be f with **any** Fourier multiplier periodic modulo c. The finite additive characters span such multipliers, so F is a linear combination of translates by x/c. It has integral periods and is invariant under the principal congruence subgroup Γ(c²), since conjugating its elements by a translation x/c still gives an integral determinant-one matrix. Use point maps and the same composition convention as in the single-prime proof.

Set g=c², choose h with bh≡1 mod c⁴, and put l=(b²h²−1)/g. For c=1 use h=0. In particular l is divisible by g. Define matrices by their rows.

    A = ( bh, l/b ; bg, bh )     D = ( b, 0 ; 0, 1/b )
    G = A D⁻¹ = ( h, l ; g, b²h ).

All determinants equal one. Write W F(Z)=F(AZ), with Z a point in upper half-space. The map D multiplies the horizontal coordinate by b² and the height by q. Translating G by x/c on the left, and by −b²x/c on the right, gives an integral matrix. Indeed the diagonal corrections are divisible by c and the upper-right entry becomes l−b²x². Hence evaluating F at AZ gives a dilated linear combination of translates of f, with the translation labels x replaced by b²x modulo c. In particular P W F=0, where P deletes the multiples of b. If the other filters merely delete multiples of primes dividing c, multiplication by the unit b² preserves their joint multiplier. Then W F(Z)=F(DZ).

For a nonzero residue a mod b take d≡−1/(g²a) mod b and d≡a mod g. The two requirements are compatible by coprimality. Using Tₐ for translation by a/b,

    Tₐ A T_{−d} = ( bh+ag, (l−agd)/b + (a−d)h ; bg, bh−gd ).

The upper right numerator is divisible by b since lg≡−1 mod b. The entire matrix is integral and congruent to the identity modulo g. Consequently W Tₐ F = T_d F. As a permutation of the nonzero residues, a↦−1/(g²a) is an involution. We need this involution on the translates, not an assertion that A itself squares to the identity on arbitrary functions.

## Two passes

1. **Convert each selected class into deletion.** Factor the given residue filter using the Chinese remainder theorem. At the current prime b, all other filters form a periodic multiplier modulo c. With H=P F and Q=P W, the just-proved identities give QH=H/q and Q²=I on zero-sum combinations of the nonzero translates. Therefore (q−1)(I−Q²)Eᵣ F/(1−1/q²) recovers H for the selected class r≠0. Replace each selected class by its deletion P in turn. This yields f with every index sharing a prime with the modulus removed.
2. **Undo the deletions.** Now the remaining other filters preserve their values under multiplication by b². Thus W F(Z)=F(DZ). Applying the average E₀ to W H gives (q−1)/q times the difference between F(DZ) and E₀ F(Z). Hence H−q E₀ W H/(q−1) equals F(Z)−F(DZ). The dilation series in the main proof recovers F. Remove one prime at a time until f remains. At each step c can omit all primes already restored.

Every requested nonzero Fourier coefficient has a finite dilation recursion. The transformations on the wave itself presume exact function access. No uniform bound on noisy inversion, number of point samples or signal strength as the modulus grows follows. In particular the amount of known data can be small as a fraction of the lattice yet expensive to measure.

## Checks and failure condition

[Exact integer checks](compose.py) cover all 192 choices of a marked factor and a subset of the remaining five among 1+i, 2±i, 3 and 3±2i. For all 1,312 nonzero local residues they verify the lifted matrices, congruences and involutions. They also check the translation identity for G and both polynomial divisibilities. [Counts](composition.json) are for parameter choices including different factorizations of the test, not separate spectra.

All six repeated-factor controls fail the inverse condition. When b divides c, bh≡1 mod c⁴ has no solution. This disproves direct reuse of this construction for repeated factors. It leaves other recovery mechanisms open. If the source group is relaxed to level b, the actual invisible dilation example in the main proof rules out full source recovery.

Carrier: software_orbit
Geometry: compatible reversals indexed by coprime Gaussian factors
Tape-native loop: convert one class to deletion, compose and undo the deletions
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error compose.py --check
Hardware dependency: none
