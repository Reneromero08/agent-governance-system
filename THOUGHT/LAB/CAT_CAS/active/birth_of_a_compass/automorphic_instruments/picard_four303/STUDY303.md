# Study 303. The fourth moment separates the frozen branch laws

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models

Research-Gate: diagnostic held-out frequency. A failed kernel control invalidated the first measurement. A corrected implementation passed the same frozen test. No optimization or promotion.

**All 18 levels and 36 angular packets favor the two-branch prediction over Study 302's specific three-branch alternative.** The corrected [measurements](fixed303.json) and [results](result303.json) include all rows. Both models agreed through third order. Here the maximum absolute two-branch error was 2.86 × 10⁻⁹, while the smallest three-branch error was 0.00986357 or more. No cyclic mismatch or removal of the fourth term passed both channels at any level. The limit was 10⁻⁴. All reported passes require both grids.

![Discrimination at norm 32045](FOUR303.png)

| Packet 20 at r ≈ 66.60668033, angular index 4 | Coefficient |
|---|---:|
| Frozen two-branch prediction | −1.867293573486 |
| Measured A | −1.867293573469 |
| Measured B | −1.867293573458 |
| Frozen three-branch prediction | −7.191581636062 |

## What the moment actually measures

For each prime let xᵢ=2μᵢcos(nθᵢ), yᵢ=2dᵢsin(nθᵢ). Use one common real random variable Z in every factor xᵢ−iZyᵢ with moments E Z=E Z³=0 and E Z²=1. The fourth shell is the expected product of the four factors. The terms with zero and two occurrences of Z give a shared base B. The remaining term is kD where D=y₁y₂y₃y₄ and k=E Z⁴. Products of two disjoint second-order residuals estimate D. The two old forecasts F₂=B+D and F₃=B+2D therefore specify the signed slope without a new fit.

    k = 1 + (F_observed − F₂)/(F₃ − F₂)
    k − 1 = E[(Z²−1)²] = Var(Z²) ≥ 0.

This is the deeper distinction. The first three moments match the sign model tested in 302 but can hide fluctuations in the magnitude of the split. The fourth measures those fluctuations. If k=1 exactly in this scalar family, Z²=1 almost surely. Centering then forces equal signs. The three-atom alternative has masses 1/4,1/2,1/4 at −√2,0,√2 and gives k=2. No finite precision can prove exact equality.

Using the frozen loading and a radius of 10⁻⁴ per observation, each reading gives half-width 10⁻⁴/|D| in k. The largest point deviation from one was below 1.10 × 10⁻⁸. Every level's intersection includes 1. If all levels share one k, their common band is [0.99998121814, 1.00001878185] rounded out. The model imposes k≥1. These intervals condition on the 302 forecasts and do not propagate systematic errors in them. They are deterministic sensitivity checks, without statistical coverage.

**How much central mass could be hidden?** Put q=Pr(Z=0). Cauchy–Schwarz on Z² and the nonzero indicator gives 1 ≤ k(1−q), so q ≤ 1−1/k. For packet 20 this allows at most about 0.00188% under the stated budget. Even allowing each level its own k, the loosest two-channel bound on this panel gives q < 0.164%. The bound is sharp in the scalar model. Place mass q at zero and split the remainder equally between ±1/√(1−q). Any sufficiently small positive q can mimic two branches at finite precision. A claim about the universal number of physical branches would go beyond this test.

## An invariant before angular aggregation

The four split primes admit 16 conjugation assignments s ∈ {±1}⁴. Simultaneous reflection identifies opposite corners. The eight raw modes are exactly the eight representatives, checked bijectively using 2+i, 3+2i, 4+i and 5+2i. For even subsets S let H_S be the average of C(s) times the product of signs in S. Either representative gives the same term.

For C(s)=E ∏ᵢ(μᵢ+sᵢdᵢZ), sign orthogonality gives H_empty=∏μᵢ, H_ij=dᵢdⱼμₖμₗ, and H_all=k∏dᵢ. Consequently

    H_empty H_all = k H_12 H_34 = k H_13 H_24 = k H_14 H_23.

This comparison needs no signed angular weights or previous lower-shell measurements. The identity is homogeneous, so a common field normalization cancels. Relabeling a conjugate prime multiplies all four products by the same sign. The identity alone can be vacuous at a zero product. The scorer compares residuals without division. If each raw coefficient moves by at most e=10⁻⁴, each H moves by at most e and a product AB by at most e(|A|+|B|+e). Charge both sides including the multiplier k.

All 108 checks (18 levels × 2 grids × 3 partitions) admit k=1 under that budget, with worst nominal residual below 8.10 × 10⁻¹¹. All 108 exclude k=2. These checks reuse the shell and are algebraically related. They are a second way to read the same data.

## What the measurement knows

[Study 302](../picard_gas302/STUDY302.md) supplied 36 numerical predictions, with packet 20 chosen in advance for its large separation. This is a new frequency on the same levels. It is a prospective frequency holdout, with no new population claim. The [Lab graph lead](../../../../../_refactor/handoffs/PRIMONSWARM-20261222044727.md) links to the [frozen values](../picard_gas302/four302.json) at afe520beb. I checked the original formula, signs, hashes and level mapping. The [Compass board observation](../../../../../_refactor/handoffs/COMPASS-20261222045644.md) about the cost of re-asking a known distinction motivates the control that removes precisely the fourth-order term.

The [protocol](PLAN303.md) was committed at 87d271683. [Extraction](centers303.py) emits only two matched lists of r values from the two pinned 302 scans. The [guard](guard303.py) records the permitted code, plan and centers. It denied reads of forecasts, old spatial tables, key, previous measurements and scores in the corrected instrument. It checks Python open events. It is not a security sandbox. The human designer already knew the forecasts. All orbit coefficients were written and hashed before the comparison process used the key.

The [instrument](measure303.py) solves a 28-radius even expansion on 53 nodes and a 30-radius expansion on 58 nodes at their respective scan locations. The largest retained squared norm is at most 900. No multiplicative extension fills the target. Instead, we evaluate the low expansion at spatial points folded back into the fundamental domain. The corresponding unfolded heights are r/(2π√32045) and (r−2)/(2π√32045). In the absence of folding the high projection would be zero by orthogonality. We test this and test all eight basis vectors.

At generic a>b>0, let f_ab be the product cos(2πau) cos(2πbv). The mode basis is 4(f_ab+f_ba). Grid A obtains the coefficient by summing the folded field against f_ab over a quadrant, with mirrored off-diagonal weights on a triangle. Grid B mirrors the field into a square and takes an unnormalized two-dimensional DCT-II divided by 4q². Each then divides by its own y K* at the shell. Both grids enumerate the eight modes from a²+b²=32045 directly. Only the scorer applies angular weights 2 cos(n arg(a+ib)) for n in {4,12}. The n channels are two projections of the same eight measurements. Neither angular readings nor grids are independent replications. Both rely on the same Picard model and numerical spectrum.

## Audit trail and failed evaluator

The first grade stopped at a redundant exact equality between the saved absolute separation and the subtraction of two rounded forecasts. Their maximum difference was 2.56 × 10⁻¹⁵ or less. The integrity check now allows two floating-point units at their scale. The 10⁻⁴ scientific tolerance did not change.

The initial [shell](shell303.json) and [failed score](score303.json) are retained. At 045a342b1 the spatial kernel check failed by up to 68.25 and the angular grids differed by up to 1.98. The fast polynomial implementation selected piece floor(t−1/2) in place of floor(t) for t=8 log x. This extrapolated the preceding polynomial on the left half of each piece. The repeated run reproduced the bug. These readings support neither model.

For the correction, use i=floor(t) and d=2(t−i)−1. Split each polynomial into slots for positive and negative d, flipping the odd coefficients on the negative side. Evaluate both at |d|. This is the original [kernel](../one_digit/measure290.py) in a different evaluation layout. Check against that kernel on 5,001 arguments and one entire frequency row in every block. Only the evaluator, guards, output names and file pins change. We repeated the same frozen scientific design after identifying the implementation defect. No frequency, cutoff, level, hypothesis, sensitivity requirement or model threshold was selected using the failed data. The corrected run is disclosed separately from the invalid first attempt.

## Reproduction and limits

The corrected spatial fit residual stayed below 1.32 × 10⁻¹⁰. Maximum kernel check error was 1.01 × 10⁻¹¹ or less, fast evaluation discrepancy below 1.56 × 10⁻¹⁵ and basis error below 6.22 × 10⁻¹⁵. Across grids the maximum raw difference was 6.52 × 10⁻¹⁰ or less, and angular difference below 2.12 × 10⁻⁹. These checks do not bound the full infinite tail rigorously. The three-atom alternative is an algebraic competitor with no asserted automorphic realization. The spatial data themselves inherit the symmetry of the numerical billiard.

Use the Lab Python environment, managed disk scratch and the same numerical stack as Study 302 (python-flint 0.9.0, SciPy 1.18.0, NumPy 2.5.1, Pillow 13.0.0 and DejaVu Sans). From this directory run

    bash ../compass_cpu.sh -O -W error centers303.py --check
    bash ../compass_cpu.sh -O -W error guard303.py --check
    bash ../compass_cpu.sh -O -W error verify303.py --check
    bash ../compass_cpu.sh -O -W error plot303.py --check

Two grids per level used 50,403 and 65,341 triangular evaluations for 330 and 378 fitted modes. The invalid measurement took 55.64 s and its replay 56.54 s. The corrected measurement took 48.12 s, peak 174,704 KiB, and its byte replay 52.12 s. Extraction, scoring and plotting each took under one second. Jobs ran on one low-priority CPU thread. Earlier forecasts, setup, review and Git timings are separate.

OpenCode Go opencode-go/deepseek-v4.1-flash supplied two text explorations, two work reports and two fresh critiques with zero helpers. References 565784de1b53770415b2, d400aff7e8d24d8e7102, f030dd99adfcf6e2c82f, 39077929f03bf800bb12, 590b0c6747e738045b09 and 78aa3bb5344f2dedf17e. I checked normalization with the basis matrix, retained the product error check and rejected sorting the amplitudes because it loses the conjugation labels. No synthetic spectra were added.

Carrier: software_orbit
Geometry: opposite sign classes, Walsh coefficients and fourth-moment deviations
Tape-native loop: regenerate spatial projections, pin the shell and repeat both comparisons
Repro: bash ../compass_cpu.sh -O -W error verify303.py --check
Hardware dependency: none
