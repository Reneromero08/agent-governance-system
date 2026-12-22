# Study 300. Can the Compass discover which local choices fit one global wave?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility

Research-Gate: diagnostic frozen coordinate transfer, one fresh band, no tuning or promotion.

**Yes on this finite test.** From nine scalar responses per instrument the learner recovered the correct relative branch assignment at all **16 of 16** numerical Picard candidates in 64.30 ≤ r < 65.80. This held in the original coordinates, after a real rotation, and after a complex unitary change of coordinates, on two reconstruction grids each. All 48 alternatives at the level of physical assignments lost, including the weakest one. A direct singular-vector calculation also recovered all 16. No advantage over direct linear algebra is established.

The sharper forecast was **which prime could have its branches exchanged with the smallest increase in incompatibility**. The joint rule got 16/16. Choosing the smallest share of the signal got 9/16. Choosing the least sensitive direction got 5/16. The three costs are tied together geometrically.

![Per-level reversal costs and two shapes of the resulting triangle](GLOBAL300.png)

## A local ambiguity with four answers

The three Gaussian primes are 2+i, 3+2i and 4+i. Under the paired model of [Study 286](../one_digit/STUDY286.md), each prime j has two real branch weights mⱼ ± dⱼ. At any prime, swapping the signs leaves the unordered pair and all its unordered prime-power recurrences unchanged. The same holds for the product of the two local factors at the same argument. A simultaneous reversal of all three swaps the names of the branches. The remaining four possibilities are the original and the three single reversals. They have the same diagonal of K=ddᵀ. They disagree on its cross terms when all entries of d are nonzero.

This is the complement ambiguity from the switch experiment in continuous coordinates. Local unordered observations lose the relative pairing. An odd spatial wave must admit one consistent choice. We predicted that choice up to simultaneous exchange. Only relative orientation and the normalized shares are tested. The question does not require recovering the total size or the means.

The [graph lead](../../../../../_refactor/handoffs/KBQA-20261220071112.md) suggested testing alternatives that agree on the original measurements. Its [source](../../../riemann_holtz_2612/PHASE_BALANCE.md) concerns another model. Here the control is exchange at just one prime, not a random reshuffle that also breaks local arithmetic. [Study 295](../picard_powers295/STUDY295.md) already showed that random local weights equipped with the arithmetic recurrence could pass a pure-power test. The [Compass board](../../../../../_refactor/handoffs/COMPASS-20261222033628.md) motivated keeping the strongest direct baseline.

## What was discovered and what we supplied

The [plan](PLAN300.md) and instrument were fixed in 8b7d97d5c. At locations found by the first scan, we supply odd spatial inversion equations at three new heights. T contains three prime columns, N contains all other retained columns, U maps a local coordinate vector z back into the physical prime basis. The instrument can answer

    q(z) = min_x ‖T U z + N x‖².

It measures how badly a proposed prime triple fits after allowing every retained nuisance mode to adjust. The answer is computable by projecting off the column span of N. Write B=(I−NN⁺)T. Then q(z)=z*U*HUz with H=B*B. This explains why changing basis in the other modes cannot matter when their span stays fixed. The scalar instrument does real work. No claim of nine cheap raw wave measurements follows.

The [learner](learn300.py) received only [shuffled nine-number packets](packet300.json). It tried a diagonal quadratic, a real symmetric quadratic, then a complex Hermitian quadratic. It used three coordinate probes and three pairs each of real and imaginary sums. For i<j the latter gives q(eᵢ+i eⱼ) = Hᵢᵢ+Hⱼⱼ−2 Im Hᵢⱼ in the local frame. No matrix, wave locations, labels, transforms or reference coefficients were supplied to the learner. It inferred one low-cost line in all 96 cases. For a unit vector v on the line, P=vv* removes an arbitrary phase. The [auditor](decode300.py) alone transports local predictions by U P U*. This is covariance under known changes of frame. Inferring a missing coordinate dictionary would be another problem.

The three-dimensional interface, parity, primes, quadratic model family, least-direction rule and paired Hecke interpretation were supplied. A full odd right singular vector restricted to the three coordinates reaches the same accuracy. In the ideal rank-one case this is expected. If T v + N x = 0 then B v = 0, and conversely B v = 0 gives an extension in the finite column space. The independent content is the agreement with **even** measurements, not the equivalence of two odd solves.

## Independent check

[Prediction](pred300.json), [frame translation and costs](forecast300.json), [supplement](LAW300.md) and [scoring code](verify300.py) were committed at 517bbf1a4 before the second acquisition. [Search B](reference300.py) used its own grid, heights, radius and nodes. It received no centers. For each of its locations, two even cosine solves obtained a reference from different observables

    Kᵢᵢ = 1+C(pᵢ²)−C(pᵢ)²
    Kᵢⱼ = (C(pᵢpⱼ)−C(pᵢ conjugate(pⱼ)))/2.

The target is K/trace K, using all three diagonal entries. This avoids division by one odd prime coefficient. The even fit still normalizes its unit coefficient. [Study 280](../one_digit/STUDY280.md) gives the underlying paired interpretation subject to its simplicity assumptions. The two searches share Fourier conventions, arithmetic model and kernel implementation. They are separate numerical computations of linked equations, not independent physical measurements.

| Frozen test | Observed |
|---|---|
| Locations in A, B and union | 16, 16, 16. Maximum displacement 1.633×10⁻¹¹ |
| A with first coefficient fixed on identical matrices and grid | 16/16 matched. The coverage failure in [299](../picard_budget299/STUDY299.md) did not recur |
| Anonymous cases | 96, with 864 scalar training responses and 1,152 hidden validation responses |
| Selected family | 64 real symmetric and 32 Hermitian, tracking the real and complex frames respectively |
| Worst relative validation error | 2.613×10⁻¹⁴ |
| Largest cross-frame projector distance | 5.013×10⁻¹⁴ |
| Largest distance from the even reference | 1.213×10⁻⁹ against 10⁻⁴ |
| Smallest advantage over a wrong relative pairing | 0.0091057 in Frobenius distance |
| Diagonal-only fit | 0/96 groups passed hidden probe validation |
| Real-only fit | 64/64 real groups, 0/32 complex groups passed |
| Cyclically shifted levels | 0/16 passed the projector test |
| Three columns without nuisance elimination | 0/16 |
| Direct full odd singular vector | 16/16 |

[Scores](score300.json) take the worst comparison across resolutions and frames. Repeats are correlated. There are 16 physical candidates, not 96 independent wave discoveries. No claim of spectral completeness or proof of actual automorphic existence follows from agreement of numerical searches.

## Why the weakest prime changes

Use H in the physical frame, divided by its largest eigenvalue, and λ its smallest eigenvalue. Dᵢ reverses just the ith coordinate. The [supplement](LAW300.md) fixed the prediction while the first acquisition was underway, before independent grading. Expanding the reflection and using HP=PH=λP gives

    Δᵢ = tr(H Dᵢ P Dᵢ) − tr(H P) = 4 Pᵢᵢ (Hᵢᵢ−λ).

The first factor after 4 is how much of the normalized direction sits at that prime. The second is how costly a unit perturbation there is above the minimum. They are derived from the same instrument and need not be statistically independent. For calibration the left side was recomputed with the independently acquired even K/trace K. Its worst deviation from the forecast was 3.484×10⁻¹⁰. The smallest increase was 3.794×10⁻⁵. All 48 physical alternatives cost more. These costs use the learned odd equations on both sides. The even reference independently supplies the proposed orientation, not a separately measured cost.

At r≈65.313976492 the first grid gives an especially clear example.

| Prime | Signal share | Sensitivity | Reversal cost |
|---|---:|---:|---:|
| 2+i | 0.04518 | 0.95413 | 0.17243 |
| 3+2i | 0.59254 | 0.07705 | 0.18261 |
| 4+i | 0.36228 | 0.11085 | **0.16063** |

The first prime carries the least signal. The second faces the least sensitivity. The third can reverse most quietly. A passive change of coordinates transports the reflection too. Reversing an arbitrary axis of a rotated input would usually be a different physical intervention.

## A triangle hiding in the costs

This consequence was derived **after** grading. It is an algebraic check on the same observations. In the real physical basis let R=(H−λI)¹ᐟ² and bᵢ=2vᵢ R eᵢ. Because Rv=0, the three bᵢ sum to zero. Their squared lengths are exactly Δᵢ. Draw them head to tail. They close, and their side lengths are the square roots of the costs. More generally reversing any subset S costs ‖Σᵢ∈S bᵢ‖². Complementary subsets are indistinguishable. This gives a direct connection back to the four-switch observer. With more primes, different nonempty partial sums can also be small.

For three primes the area A has a simple factorization. Let μ₂, μ₃ be the other two eigenvalues of H−λI. Its adjugate equals μ₂μ₃P in the simple-line case. Thus the two-by-two principal minor on indices 1,2 is μ₂μ₃P₃₃. Taking one quarter of the Gram determinant for b₁,b₂ gives

    A² = 4 μ₂ μ₃ P₁₁ P₂₂ P₃₃.

An absent prime component or a second null direction collapses the area. A thin triangle alone cannot say which cause applies. For example H=diag(0,1,1) has a unique lowest line but no visible reversal of that line, while H=diag(0,0,1) lacks uniqueness. This formula assumes real physical axes after transporting back. A generic complex representation must carry the physical axes with it.

[Triangle check](triangle300.json) found minimum side-sum slack 0.003413 on even-reference costs. [Area check](area300.json) compared the formula with Heron's formula across 96 cases. Maximum absolute squared-area discrepancies were 7.07×10⁻¹⁷ within the predictor and 2.38×10⁻¹¹ using the even-reference costs. These identities are consequences of the quadratic model, not a new physical law or independent evidence of a universal polytope.

## Limits and next test

This tests compatibility with one finite spatial inversion model at a computed r. It does not rule out an infinite completion for any rejected alternative, establish uniqueness among all possible arithmetic worlds, or give a new law of black holes. The hardest remaining issue is how much an unrestricted tail could repair. A stronger test would lower-bound the residual of the best wrong assignment after allowing omitted high modes their justified growth envelope. If that lower bound stays above the numerical and measurement uncertainty, the exclusion would extend beyond this truncation. [Study 268](../one_digit/STUDY268.md) illustrates why allowing the tail matters.

## Reproducibility

The [guard](guard300.py) denies other Lab data, tests forbidden reads including the previous wave archive, and records input hashes. No prohibited read succeeded. This is an audit of Python file opens and selected operations, not operating-system isolation. [Audit key](audit300.json) and [reference](even300.json) remain separate from the learner. Two explorers, two workers and two fresh reviewers via OpenCode Go DeepSeek Flash saw text only. I corrected the suggested probe count and checked the imaginary sign on an explicit Hermitian example. Only common exchange and passive changes of frame are symmetries of the test. Individual exchanges are deliberately discriminating alternatives.

Run from this folder in the repository Python environment with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0, DejaVu Sans and managed disk Scratch.

    bash ../compass_cpu.sh -O -W error guard300.py observe --check
    bash ../compass_cpu.sh -O -W error guard300.py learn --check
    bash ../compass_cpu.sh -O -W error decode300.py --check
    bash ../compass_cpu.sh -O -W error guard300.py reference --check
    bash ../compass_cpu.sh -O -W error verify300.py --check
    bash ../compass_cpu.sh -O -W error triangle300.py --check
    bash ../compass_cpu.sh -O -W error area300.py --check
    bash ../compass_cpu.sh -O -W error plot300.py --check

Wall seconds on one low-priority CPU thread were 73.13 for search A plus the two objectives, scalar measurements and baselines, 0.45 to learn, 1.58 to decode, 52.73 for B and even fits, 4.56 to score. Peak reported RSS 188948 KiB. Additional diagnostic and plot generation took 6.95 s. All eight replay checks passed in 124.62 s. Excludes environment setup, Git and review. No performance comparison is inferred.

Carrier: software_orbit
Geometry: constrained quadratic residual and its rank-one lowest projector
Tape-native loop: replay the sealed packet and grade with independent even equations
Repro: bash ../compass_cpu.sh -O -W error verify300.py --check
Hardware dependency: none
