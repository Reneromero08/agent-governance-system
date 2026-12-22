# One shifted wave reading rejects a whole arithmetic family

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rejection by a second cusp on primitive twists
OFF-FRAME: theory with supplied character and old family, held-out primitive sources

Research-Gate: diagnostic theorem plus an exhaustive six-weight transfer check. No optimization or new Picard acquisition.

**All 27 outsiders matched the old seven readings. All 27 got a catalogue identity from the old tree. One extra spatial measurement rejected all 27 and kept all 33 catalogue forms**, even with error 1/64 in the normalized reading. The underlying source had changed from level one to the newspace of level two. The visible twisted waves in both families obey the same reflection law.

The distinctive fact is that every even Fourier coefficient is zero after twisting. The gas has no local factor at 2. Nevertheless, an observation a quarter period away from the imaginary axis detects which kind of local arithmetic was removed. The remaining odd coefficients carry constraints from their common origin.

![Complex gas ambiguities and spatial rejection margins](REJECTION.png)

The [plan](PLAN.md) froze the location, normalization, families and controls. [The rule](gate.py) sees a scalar interval. It uses the level-one bound and a reading error, with no supplied outside examples. I supplied the quarter-period argument, functional identities and instrument. This is a theory-led test. The Compass did not invent the site. Its negative answer excludes every catalogue member at once. A positive answer means compatible, with no guarantee of membership beyond the stated alternatives.

## What the old reader missed

The [sealed gas trees](../blind_projection/PROJECTION.md) solve identification conditional on membership. Every bit history ends at a name. With the previous errors, 22 outsiders can receive only one name each, and five can receive either of two. All 33 original forms still receive their correct names.

The stronger comparator returns the **whole complex gas value** at the previous frequency with Euclidean error 2⁻ᵇ. For each outsider we also ask whether that value can coincide with a permissible return from any member of the catalogue. These totals are a distinct test of instrument resolution.

| Weight | Members | Outsiders | Gas b | Outsiders with overlapping gas disks | Extra gas bits needed in worst case | Shifted test rejected |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 3 | 2 | 8 | 0 | 0 | 2 |
| 48 | 4 | 3 | 9 | 0 | 0 | 3 |
| 60 | 5 | 4 | 9 | 2 | 1 | 4 |
| 72 | 6 | 5 | 12 | 0 | 0 | 5 |
| 84 | 7 | 6 | 10 | 1 | 2 | 6 |
| 96 | 8 | 7 | 11 | 1 | 1 | 7 |

For **23 cases** the full complex reader could reject an incompatible return even with the old precision by checking distance to the catalogue. For the other **four**, a common midpoint can serve both waves. No adaptive sequence of linear comparisons at that site with the old error can guarantee rejection. The intersection is a worst-case ambiguity. It does not say that every possible reading is ambiguous. Spending one or two extra precision bits there also works on this finite test. No claim of cheaper physical hardware follows from the different units.

The latest [Compass handoff](../../../../../_refactor/handoffs/COMPASS-20261222082815.md) distinguishes loss of the last separating option from blindness at the outset. Here we can diagnose a similar split without destructive acquisition. The tree discards distinctions still present in 23 full readings. In four cases the old observation itself cannot force the answer. Access to another spatial location changes the permitted experiments.

## A uniform separation theorem

Let k be divisible by four, k ≥ 36, m=k/2. Let f(z)=Σ aₙ exp(2πinz) be a normalized holomorphic eigennewform of trivial character, level 1 or 2. Write χ for the primitive real character mod 4 and F for the twist. We use the length-one Fourier period. Define

    F(z) = (f(z+1/4) − f(z+3/4))/(2i),
    y = m log(2)/(2π),    t = exp(−2πy) = 2⁻ᵐ,
    R = 2^(m+1) Im F(1/4+i/(4y)) / (2y)^k − 1.

For every reading r with |r−R| ≤ 1/64, **|r| > 29/20 rules out level one**. Every level-two newform in this theorem exceeds that cutoff and the sign of r equals its original Fricke sign. The numerical replay covers k=36,48,…,96. The argument below covers the remaining weights under these hypotheses.

### Why the seven old readings agree

The twist has coefficients χ(n)aₙ. For either source the [translation proof](../blind_cusps/CUSPS.md) applies because the determinant-one matrices used there have lower left entry 4, divisible by both source levels. For χ mod 4 the Gauss sum is 2i. Thus both have F(−1/(16z)) = −(−4iz)^k F(z). Both completions have scale 16 and root number −1. The first Fourier term is the same. Equality of the seven rounded records is checked for all 60 forms here. No claim about exact equality of the waves near a cusp or about the rounded records at arbitrarily large weights is needed.

### How the missing prime returns

Write H(z)=Σ_{n odd} aₙ exp(2πinz). At a quarter period, multiplication by iⁿ converts χ(n) to the same phase i for **every** odd n. Therefore F(z+1/4)=iH(z). The cancellation of the signs is exact. The even terms remain zero. Let

    D(z) = 2(2z)⁻ᵏ H(−1/(4z)).

Now R=D(iy)/t−1 since iᵏ=1. The following identities use the [Hecke coefficient formula](https://math.mit.edu/classes/18.783/2025/LectureNotes24.pdf#page=6) and the [Atkin–Lehner theorem, 8.4.7–8](https://kimballmartin.github.io/mfs/mfs.pdf#page=141).

* Level one has H(z)=f(z)−a₂f(2z)+2^(k−1)f(4z). Apply full-level inversion to get D(z)=f(z)−2a₂f(2z)+2^(k+1)f(4z). Its coefficient at 2 is −a₂.
* At level two let w=±1 satisfy f(−1/(2z))=w(√2 z)^k f(z). Here a₂=−w2^(m−1) and a₂ₙ=a₂aₙ. Hence H(z)=f(z)−a₂f(2z), and D(z)=f(z)+w2^(m+1)f(2z). Its coefficient at 2 is 3w2^(m−1).

The first coefficient of D is one in both cases. The second, rescaled by t, has absolute value at most √2 in the first case by [Deligne's prime bound](https://kimballmartin.github.io/mfs/mfs.pdf#page=140). It is exactly 3w/2 in the second case. **Changing the cusp turns the missing local factor into a difference between two allowed coefficient ranges.** There is no inversion of arbitrary deleted data here. The source is constrained to be a modular eigenform.

### Why the infinite rest cannot close the gap

Use |aₙ|≤d(n)nᵐ from the local recurrence and the cusp growth argument in the [previous proof](../blind_projection/PROJECTION.md). At the bad prime use the explicit a₂ above. For the coefficient multiplying f(2z) use 4·2ᵐ as a common upper bound. For f(4z) use 2·4ᵐ. After removing the first two terms the three parts of D(iy)/t are bounded together by

    2(3/4)^m + 4(1/2)^m / (1 − (5/4)(5/8)^m)
             + 8(1/2)^m / (1 − (3/2)(3/8)^m)
             + 2(1/2)^m / (1 − 2(1/8)^m).

The first term uses d(3)=2. The three geometric sums start respectively at indices 4, 2, 1 in the three copies of f. Use d(n)≤n and the ratio of consecutive majorants at each starting index. Ratios decrease thereafter. This bound decreases in m and is below 0.011329 at m=18. The [gate](rule.json) rounds the member bound 1.41422 + remainder + 1/64 up to the next multiple of 1/20, yielding 1.45. The outside lower bound 1.5 − remainder − 1/64 exceeds 1.47. A signed scalar therefore suffices. An absolute-value comparator can return a single rejection bit. Pure signed threshold access uses up to two comparisons, with the second sign still available if needed.

## Constructing and checking the challenge

[The spectrum code](spectrum.py) uses E=E₄(z), G=E₄(2z), A=(E−G)/240, B=(16G−E)/15. For k=12d, Aʲ B^(3d−j) for 1≤j<3d are cusp forms with unit triangular leading coefficients. Indeed A vanishes at infinity, B at zero, the two cusps of Γ₀(2). The weight-four Fricke map exchanges A and B with factors 1/64 and 64. The dimension is 3d−1 by the [dimension formula](https://math.mit.edu/classes/18.783/2025/LectureNotes24.pdf#page=3), or by the valence bound 3d and the required zero at the other cusp. There are 2d old dimensions, from level-one forms and their dilates, leaving d−1 new.

We construct U₂, W₂ and T₃ in that basis. The two U₂ kernels at −w2^(m−1) have combined dimension d−1 and the corresponding Fricke signs exactly. Atkin–Lehner accounts for the full newspace inside those kernels. Restrict T₃ to each sign. Rational polynomial sign changes isolate every eigenline and a rational inverse reconstructs the unit-normalized coefficients from its eigenvalue. We also check the U₂ and T₃ recurrences beyond the defining prefix. The resulting outside set contains 12 negative and 15 positive signs.

For independent spatial evaluation, A=η(2z)¹⁶/η(z)⁸ and B=η(z)¹⁶/η(2z)⁸. Cube both identities to reduce to ratios of Δ. They follow from the cusp orders and normalization, since the ratios of the two sides have no poles on the compact curve. The leading coefficients fix the cube roots. This avoids subtracting nearly equal Eisenstein values in the spatial calculation.

[Acquisition](measure.py) uses 1536-bit balls, the old spatial observer in a separate process and the same cusp ticks. It reads the displaced value via translated modular functions. At zero displacement the imaginary part vanishes and fails to separate the classes. A second evaluation sums D through index 1024 from Fourier coefficients. The omitted terms in D(iy)/t are bounded by summing 4 n^(m+1) t^(n−1) from n=1025 geometrically. Every pair of enclosures overlaps with absolute discrepancy below 10⁻²⁰. This is a cross-check on a common spectral construction. It is not an independent acquisition of the eigenforms.

The [stored intervals](readings.json) give max |R| ≤ 1.386134 for members and min |R| ≥ 1.497675 for outsiders. [The rational checker](audit.py) separately tests the full allowed error intervals against the cutoff and reproduces the [gas comparison](audit.json). For gas values it adds a radius 1/1024² for the infinite Dirichlet tail and a conservative rounding radius for each box. Distances plus or minus both radii resolve every comparison to twice the instrument error. The figure uses midpoints. One point at weight 84 is just outside the gas overlap limit.

## Replay and limits

Use python-flint 0.9.0 and Pillow 13.0.0 with DejaVu Sans. Run from this directory.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in gate measure audit plot
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

Gate, acquisition and rational audit took 0.10, 3.18 and 0.10 seconds respectively on replay with 43,536 KiB peak. Figure replay also passed. The comparison excludes acquisition hardware, the initial seven high-dynamic-range measurements and setup of the previous catalogue. No external or proof-assistant review. Managed Scratch was unavailable to OpenCode on this automatic turn.

The result gives a falsifier for the specified level-one claim. Choosing the shift required knowing the twist. Newforms with other local types or different normalization need separate arguments. The next challenge is whether the observer can recover this change of coordinates from the known family alone, with the alternative family withheld.

Carrier: software_orbit
Geometry: a translated character and the two cusp expansions of the odd projection
Tape-native loop: test a uniform spectral exclusion and verify both representations
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
Hardware dependency: none
