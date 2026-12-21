# Study 280. Reading the odd wave from its even partner

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify280.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover the odd line from the even Fourier data and test exact rank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves coefficient ratios at fixed spectral windows
Research-Gate: diagnostic panel and an operator argument, no optimization or transfer claim

**Study 279 measured a piece of an infinite matrix. Its rank counts how many independent odd waves the even input can reach.** Under the odd simplicity hypothesis of [Study 273](STUDY273.md), any nonzero row gives the entire normalized odd Fourier series in principle. A second application of the same difference isolates the corresponding even partner. There is no need to assume simplicity of the even space.

On the twelve windows covered by the earlier wave arguments, the 2+i row fixes **480/480 signs** beyond the reference. It encloses the odd coefficients using even inversion and a growth bound derived from the odd wave. No odd fit values were fed into the inversion. The other 64 levels remain conditional.

![Signs of forty odd coefficients per level](ODD280.png)

## A four-coefficient example

With the even partner normalized at the unit, the odd norm-13 coefficient relative to norm 5 is

    W(3,2) = [C(7,4) − C(8,1)] / [1 + C(4,3) − C(5,0)].

The same denominator serves every mode of the anchor row. On ID 3 the old interval [−0.30081, −0.29873] narrows to [−0.299772713, −0.299768829] after outward rounding, about 536 times tighter. The anchor intervals at norm 13 were narrower on 11/12 windows, with a median width ratio of 16.7. ID 6 was wider. These are comparisons of widths on reused windows. The three prime rows each overlap the earlier norm-13 interval on all twelve.

## Results on the whole archive

The [plan](PLAN280.md) was written before running the [inversion](probe280.py) and is stored with its results. We used 88,220 equations over the same 76 seeds, with 110 output coordinates per level and radius at most 25. The source levels are familiar. This tests the mathematical link on the archive. It provides no fresh population or physical observations.

| Prime used for the difference | Nonreference modes per level | Archived values inside | Signs resolved | Cycled IDs inside |
| --- | ---: | ---: | ---: | ---: |
| 2+i | 40 | 3,040/3,040 | 2,882 | 147 |
| 3+2i | 12 | 912/912 | 888 | 30 |
| 4+i | 8 | 608/608 | 585 | 16 |
| Total | 60 | 4,560/4,560 | 4,355 | 193 |

* The 60 checks per level repeat a subset of the 40 distinct targets through other operators. All 2,128 pairwise checks of shared nonreference coordinates overlap. All 228 relative signs agree with 279. Every one of 684 two-by-two minor intervals contains zero. This last result is compatibility alone.
* All 2,964 comparisons at composite norms contain the fitted value. Dropping the lower divisor terms in the target numerator reduces agreement on affected comparisons from 1,444 to 95. The correct reference was retained. Cycling the fits by one ID gives 0/720 on the first twelve, 193/4,560 overall.
* All 228 reference intervals exclude zero. Of 205 unresolved signs across the three rows, 158 come from the longest row. Every one of those 158 is at squared length 90 or above. This describes the present precision and grid. The [archived fits](trials271.json) are numerical points, even on the twelve enclosed windows.
* The fourth-moment check is compatible with a pure partner on all 76 levels. Only 43 fourth-moment intervals, including all twelve enclosed cases, exclude zero and allow division directly. Passing this check cannot certify purity. The proof selects the partner by construction.

## Why the identity reaches the infinite wave

Work at **one exact Laplace eigenvalue** in the unit-invariant cuspidal Picard model. Let F be an even wave, c_m its complex Fourier coefficient, L the operation of taking coefficient 1 and a = 2+i. Normalize the odd wave ψ by c_a(ψ)=1, so its coefficients W_m are the ratios in the real sine convention of [270](STUDY270.md). Use the commuting self-adjoint operators of [§5.1](https://arxiv.org/pdf/2507.08788#page=19) and their general Fourier action in [Appendix B, equation 144](https://arxiv.org/pdf/2507.08788#page=34). Reflection interchanges T_p and T_p̄. Define

    D_p = T_p − T_p̄      P = D_a      H(p,m) = c_m(D_p F).

For a Gaussian prime p the directly implementable row is

    H(p,m) = c_{pm}(F) − c_{p̄m}(F) + [p divides m] c_{m/p}(F) − [p̄ divides m] c_{m/p̄}(F).

The coefficient at a nonintegral subscript vanishes. This uses no product fit. Even coefficients fold to the closed octant. The two lower terms are essential. In particular H(a,a) = c_{a²}(F) − c_5(F) + c_1(F). For unit normalization the three-prime block is exactly the array called twice the odd Gram matrix in [279](STUDY279.md). Here we can reason about its rank without a probability distribution.

**The invariant is the dimension of the odd responses.** Allow every nonzero Gaussian index p and m, using the full divisor sum for composite p. Since L(T_m f) = c_m(f) and D_p F is odd,

    H(p,m) = L(D_m D_p F)/2 = H(m,p).

The rank of the full array equals the dimension of the span of all D_p F. Indeed, any linear combination of rows vanishes precisely when the corresponding odd wave has every Fourier coefficient zero. Equivalently this is the odd part of the space generated from F by Hecke products. Products reduce to sums of individual operators by the Hecke relations, or by applying equation 81 in each joint eigenspace. Odd projection of T_p F gives D_p F / 2. A finite nonzero minor supplies a lower bound. Small minors in a finite block alone give no upper bound.

If the odd space at that eigenvalue is simple, each D_p F is a multiple of ψ. At index a that multiple is H(p,a). Symmetry now gives

    H(p,m) = H(a,a) W_p W_m.

Consequently a nonzero anchor row recovers **every** normalized odd coefficient as H(a,m)/H(a,a). Each recovered coefficient needs only the indicated local neighbors in the even spectrum. An infinite row would require infinitely many measurements. This argument allows additional even states at the same eigenvalue. At a nearby eigenvalue inside the same window the conclusion need not apply.

## The second application separates the coupled part

Let g = Pψ/2, so L(g)=1. As in [273](STUDY273.md), P²ψ = λψ with λ positive by self-adjointness and the nonzero unit coefficient of Pψ. Hence Pg = λψ/2. For any F at this eigenvalue,

    PF = H(a,a) ψ,       P²F = 2 H(a,a) g.

On the even space P²/λ is the orthogonal projection onto the line through g. Every vector orthogonal to g is killed by P and by every D_p. Thus applying P twice and normalizing by the unit coefficient recovers the particular even partner whenever H(a,a) is nonzero. This gives a way to extract the partner even if F itself is a mixture. Together ψ and g span an invariant two-dimensional space by the argument in 273. Additional silent even directions can remain outside it.

For L(F)=1 write M_j = L(P^j F). Then M₄ = λ M₂. When M₂ is nonzero, M₂²/M₄ is the unit coefficient of the projected component. It is a signed amplitude, with no general probability interpretation. A pure partner requires M₄ = M₂². An extra even component with zero unit coefficient can evade this scalar check. The verifier computes M₄ by recursive Fourier action and separately by expanding the prime powers. In the notation of 279, upper case conjugates a prime.

    M₂ = 2 (1 + C_aa − C_aA)
    M₄ = 10 + 18 C_aa − 16 C_aA + 2 C_aaaa − 8 C_aaaA + 6 C_aaAA

This test uses the difference between conjugate operations. Study 278's fourth moment used one local response.

**Counterexamples.** In the exact software control each operator swaps an even and odd coordinate with a specified multiplier. Two such operations with multipliers 2 and −1 on a common block annihilate an extra even coordinate. Mixing one third of the visible even vector with two thirds of the silent one leaves all normalized ratios unchanged. The projected unit is 1/3. In another example the second block also has an active odd direction and both multipliers there are 1. The two-by-two determinant becomes 1/2. These are tests of operator algebra. They assert no extra Picard states.

## Linking the numerical enclosure to a wave that exists

We reuse the reported occupancy, odd simplicity, and nonzero anchor results of [270](STUDY270.md) and [271](STUDY271.md) only on IDs 0–11. The [verifier](verify280.py) checks their archived flags, seed correspondence and bounds. This run does not independently redo those PDE arguments.

The key step is to put **g itself** into the even inversion bounds. The odd field estimate gives |W_m| ≤ R |m| / 2 with R ≤ 109 on these twelve windows. For g = Pψ/2, charge two upper and at most two lower coefficients. Then

    |c_m(g)| ≤ R (√5 + 1/√5) |m| / 2 < 150 |m|.

There is no local temperedness assumption here. We replaced the divisor counts in the [278 inversion](measure278.py) by 150 times the ceiling of the length for nonunit modes. The tail bound for 4 times length is multiplied by 150/4. The same spectral uncertainty of 10⁻⁷, two inversion grids and ball checks apply. The unit is fixed exactly. Thus the intervals enclose a known candidate under the earlier wave arguments, irrespective of which other even solutions exist. In the 64 remaining windows the growth bound and wave hypotheses are conditional. Numerical fits there are comparisons only.

## Evidence and replay

The gate required the diagnostic label first. After grading we changed only “single diagnostic” to “diagnostic single” in the plan header and refreshed the corresponding plan and shard hash fields. The original plan SHA-256 was `634b907a016de69e862d877db0902456fc8febf5bd87af61339b877bc4d54444`. Inverting that wording change reproduces the original plan. All numerical fields remained unchanged.

[Exact scores](score280.json) include each row, missing signs as zero-containing intervals, fourth-moment diagnostics and the finite controls. The numerical inputs are [shard 0](partner280_0.json), [shard 1](partner280_1.json) and [shard 2](partner280_2.json). Compare [first four odd fits](first272.json) and [remaining fits](trials271.json). Study 279's numerical rows enter only the comparison of signs. The growth bound and exact operator arguments are on paper. There is no new Lean or PDE certificate.

From this directory with managed disk Scratch run `bash ../compass_cpu.sh verify280.py --check` and `bash ../compass_cpu.sh plot280.py --check`. Full numerical replay uses `bash ../compass_cpu.sh probe280.py N --check` for N = 0, 1, 2 in the earlier inversion environment with python-flint 0.9.0, NumPy and SciPy. Chart replay uses Pillow and DejaVu Sans.

**Open test.** Can the Compass expose a second reachable odd direction when the simple-line premise is withdrawn? One strictly nonzero minor would do it. Test a controlled two-wave mixture with known spectral provenance and a single-wave instrument fault separately. A mixture across different eigenvalues tests the detector only and says nothing about multiplicity at one eigenvalue.

Carrier: catalytic_tape
Geometry: conjugate Hecke differences and odd Fourier projection
Tape-native loop: borrow the inversion interface, replace the envelope, recover ratios and restore bindings
Repro: bash ../compass_cpu.sh verify280.py --check
Hardware dependency: none
