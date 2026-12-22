# Study 304. Two questions for a hidden branch

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify304.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover measurements that break square-free branch ambiguity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new repeated-prime shells on the 18 Study 302 locations
OFF-FRAME: finite Hecke mixture identifiability and numerical Picard transfer

Research-Gate: diagnostic prospective shell test on a fixed numerical archive. No optimization claim or promotion.

**The Compass found two angular readings separating all nine specified models. The numerical waves matched the original two-branch assignment on 18/18 levels.** Both grids excluded every tested ±1/8 local refinement. No additional branch was detected. Separation of counterfactual models is algebraic. The archive supplies no known positive example of those hidden alternatives.

| Selected norm | Angular index | Sites tested | Role |
|---|---:|---|---|
| 21025 = (5 × 29)² | 4 | 5 and 29 | Angular contrast |
| 48841 = (13 × 17)² | 0 | 13 and 17 | Ordinary norm sum |

![Two measurements, nine predicted offsets](SPLIT304.png)

| Check on both spatial grids | Result |
|---|---:|
| Unique two-reading matches | 18/18 |
| Same unique answer with four simpler probes | 18/18 |
| Unique matches after removing either chosen reading | 0/18 each |
| Any match after cyclically shifting the level key | 0/18 |
| Worst error of unsplit forecast across chosen shells | 3.63 × 10⁻⁹ or less |
| Closest split error, worst reading of its pair | 0.000855685 or more |

Packet 14 at r≈66.53146176 was the hardest predicted case. The two grid-A shifts from baseline were within 1.1 × 10⁻⁹ of zero. The nearest alternative, splitting the mean at prime norm 5, predicts a positive 0.000855685 shift in the first reading. The other reading is unchanged. Each reading alone admits the original assignment and the four local refinements at the other two primes.

**Resource verdict.** Choose the two high shells to minimize the number of reported real answers in this menu. For the current spatial solver, prefer the four simple probes. The selected pair took 251,704 folded point evaluations per level across both grids, versus 18,544 for the four low shells, about 13.57 times as many. The fits and prior calibration are shared. The four low shells give a larger model margin and the positive quantity derived below. Cheaper communication and cheaper acquisition rank these instruments differently.

## The blind spot is bigger than one fourth moment

Assume four real conjugate Hecke weight pairs Mᵢ ± Dᵢ at 2+i, 3+2i, 4+i, 5+2i. Write their rational norms as pᵢ=5,13,17,29. The original model fixes Mᵢ=μᵢ and Dᵢ=dᵢR, where R is a common fair sign. The eight alternatives add δS to one of the eight real coordinates. S is a second, independent fair sign and δ=1/8. A change of M moves both local weights together. A change of D moves them apart. The extra sign is averaged over, so each alternative has four component assignments.

Take any product using each prime at most once. Conditional on R the changed factor is affine in S, and the others do not depend on S. Its average is exactly unchanged. This proves equality for *all* square-free responses supported on these primes, including every orbit at 32045 and both angular readings in [Study 303](../picard_four303/STUDY303.md). It even holds for a centered perturbation with zero conditional mean given the old weights. Looking at more combinations of distinct primes alone cannot identify this local refinement.

This is why the fourth moment in 303 could exclude a particular three-atom **common scalar** law and still miss a fourth branch here. It measured a mixed product on four distinct coordinates. A coordinate-specific variance requires the same coordinate at least twice. In exponent coordinates the entire binary cube {0,1}⁴ is blind. Moving just one exponent from 1 to 2 creates a different observable.

## What the Compass had to discover

The [protocol](PLAN304.md) at 79a978ba2 fixed the 18 known locations, the nine competing assignments, the allowed arithmetic, query cost and error model. The graph led to the [303 handoff](../../../../../_refactor/handoffs/PRIMONSWARM-20261222051258.md). The [Compass board](../../../../../_refactor/handoffs/COMPASS-20261222052207.md) suggests distinguishing access to a new experiment from gains inside an unchanged menu. The proof above handles the old menu.

[Design](design304.py) takes only the earlier anonymous angular n=4 records from [302](../picard_gas302/pred302.json) as data. It uses the four singles and five originally measured pairs. It ignores the earlier predictions for 17×29 and the triples. With θᵢ the prime argument, divide Fᵢ by 2 cos(nθᵢ) to estimate μᵢ. Recover dᵢdⱼ=(FᵢFⱼ−Fᵢⱼ)/(4 sin(nθᵢ)sin(nθⱼ)) under the paired convention. Recover d₁² from products 12 and 13 divided by 23, orient d₁ positive, then propagate the other three. The extra measured edge gives a consistency check below 1.36 × 10⁻¹⁰. These numbers describe the baseline and are not measured calibration truths.

For a measurement of angular index n at rational prime exponent e, the local response sums

    U_j(M+D) U_(e−j)(M−D) exp(−inθ(2j−e))    for j=0,…,e.

Here U₀=1, U₁=t and Uⱼ₊₁=tUⱼ−Uⱼ₋₁. The designer multiplies local responses then averages over both signs. It enumerated all 378 allowed single measurements, **71,253** unordered pairs, 18 priors and all 36 unordered model comparisons. It ranks designs by their smallest infinity distance between predicted readings over that entire panel. With ±10⁻⁴ independent error, two predictions are guaranteed distinguishable only if this distance exceeds 0.0002. No repetition rule, winning address or angle was supplied. The hypothesis family, priors, grammar, degree and radius caps were supplied. Both forecasts and the six norm-only requests were sealed at 1f2fbcadc.

All 105 square-free menu entries agreed across models to 7.11 × 10⁻¹⁵ or better. Disabling the extra sign brought the largest difference to zero. Every single had a tie. The winning pair is minimal in this menu for a structural reason. A measurement seeing a split at site i must have eᵢ≥2. Total degree four therefore covers at most two sites. A two-query solution must be two disjoint double squares. Of the three pairings, only (5,29) and (13,17) fit the radius cap 221. The others require 377 or 493. This explains which part of the discovery was forced by the menu. The angular choice and stability across all 18 priors still had to be tested.

## Audit without the enumerator

Set c=2 cos(2nθ). Summing the conjugate prime squares and the rational class gives

    L = (c+1) M² + (c−1) D² − c − 4i MD sin(2nθ).

The −c term comes from both Hecke subtractions. At zero angle this becomes 3M²+D²−2. The baseline response at p²q² is Re(Lₚ L_q) with d oriented by R=+1. A split at p adds δ²(cₚ+1) Re L_q for M or δ²(cₚ−1) Re L_q for D. Other sites leave it unchanged. An independent expansion over all allowed four-site covers and angle pairs gives exactly the same two viable designs. A draft of this cross-check double-counted the Hecke subtraction and was corrected against the expansion before grading. The enumerator and sealed choices were unchanged.

| Angular indices on 21025 and 48841 | Worst model separation |
|---|---:|
| 4 and 0 | 0.00085568504 |
| 4 and 12 | 0.00022110426 |
| Four independent squares, all n=0 | 0.015625 |

The chosen pair has 4.28 times the separation required for the registered error. The direct comparator has 18.26 times the winning pair's margin and uses much smaller spatial grids. Under this model the selected responses to a single split scale quadratically with δ. The worst split-to-baseline distance permits guaranteed detection above δ≈0.06043, versus 0.01414 for the four direct probes. These are design-level sensitivity estimates holding the priors fixed. Knowing the split scale matters. At n=0, an M split and a D split of √3 times its size have identical offsets at that site. Two readings do not generally identify an unknown type and arbitrary amplitude.

## The stronger invariant links two studies

Can we test the common-scalar assumption itself? Here is a conditional theorem with a larger domain than the nine-model decoder. Let Mᵢ,Dᵢ have any joint real distribution with the required finite moments, and suppose the observed single means are μᵢ. Use any fixed nonzero scales dᵢ with mutually consistent signs. Put Xᵢ=Dᵢ/dᵢ. The cycle C uses edges (5,17),(17,13),(13,29),(29,5). Every one was directly measured in [Study 302](../picard_gas302/STUDY302.md). The predicted 17×29 is absent.

Let Aᵢ be the zero-angle response at pᵢ² and let Bᵢⱼ=E[DᵢDⱼ]. Form

    W = Σᵢ (Aᵢ + 2 − 3 μᵢ²)/dᵢ² − Σ_{ij in C} Bᵢⱼ/(dᵢ dⱼ)
      = 3 Σᵢ Var(Mᵢ)/dᵢ² + (1/2) Σ_{ij in C} E[(Xᵢ−Xⱼ)²] ≥ 0.

Indeed Aᵢ=3 E[Mᵢ²]+E[Dᵢ²]−2 by the prime-square formula. Each vertex occurs twice in the cycle. Expanding the differences proves the equality, even if the off-diagonal products have departed from their baseline. Any connected graph works with half-degrees as weights on the vertex terms. In this setting the identity is an observable sum of squares.

* W=0 forces every Mᵢ to equal its mean and all normalized Dᵢ to coincide almost surely, say Dᵢ=dᵢ Z. The converse holds. Dropping connectivity would permit an independent variable per component.
* If the edge moments are dᵢdⱼ, then E[Z²]=1. Under this condition the fourth orbit contrast from [303](../picard_four303/STUDY303.md) is (∏dᵢ) E[Z⁴]. If it equals ∏dᵢ exactly, E[(Z²−1)²]=0. Thus only the two simultaneous sign assignments remain on these coordinates. Reflection symmetry of the mixture gives equal masses. Reflection-averaged observations alone cannot distinguish global labels.
* The four-cycle Laplacian has eigenvalues 0,2,2,4, so E Σᵢ(Xᵢ−mean(X))² ≤ W. This controls mean-square distance from the common line. Small W alone need not control fourth moments. Rare large deviations, or splits in unrelated coordinates, still require assumptions or further measurements.

The observer needs a way to measure Bᵢⱼ without assuming a constant mean on every branch. For cᵢ=cos(nθᵢ), sᵢ=sin(nθᵢ), the real part of each mixed shell satisfies

    Fᵢⱼ(n)/4 = cᵢcⱼ E[MᵢMⱼ] − sᵢsⱼ E[DᵢDⱼ].

After scoring, the diagnostic combines the n=4 and n=12 channels from 302 and solves these two equations separately on each edge. The smallest absolute determinant exceeds 0.096. The scaled edge moments differ from one by at most 1.05 × 10⁻⁹. This checks the prior rather than simply inserting a one for each edge. The scales themselves are model-derived. No cross-channel information enters the design.

Across both grids |W| ≤ 2.26 × 10⁻⁷. If the earlier measurements and normalization are held fixed, allowing 10⁻⁴ error in each fresh square gives a W radius of 10⁻⁴ Σ 1/dᵢ², ranging from 0.000740 to 0.08171. The small dᵢ cases amplify error. This is a sensitivity calculation, without a bound on systematic error in the earlier inputs. The exact theorem does not prove literal uniqueness from the numerical panel.

## Acquisition, controls and reproducibility

The [guard](guard304.py) enforces a Python-level access list. In design it allowed its own source, the enumerator and one pinned prediction file. This file contains prior derived quantities alongside the gas decoding. Only the fields described above were used. The designer did not see the level key or any new spatial answers. The [request](request304.json) contains just six integers in increasing order, without angles or predictions. The separate measurement process allowed that request, the paired locations from 303, its own code, the guard and two shared numerical modules. Prohibited read attempts include the other's predictions or observations, old answer tables, binding key and scores. This is a script audit with shared mathematical assumptions. It does not provide a hostile-code sandbox.

[Acquisition](measure304.py) rebuilt the two even cosine fits and sampled their folded values directly. No recurrence or predicted weights were used for the new shell coefficients. Both winning norms exceed the fitted support, which ends at 784 and 900. The first three comparator squares are inside both bases. Norm 841 lies inside only the second. Grid A used triangular midpoint projection and B used a mirrored DCT at another height. Every requested shell has one rational axis, counted once. Conjugate pairs count twice. The scorer checks exact integer enumeration of all addresses. The two selected shells each have five orbits. The ordinary square shells each have two. Independent grids share a spectral model. They are consistency checks on numerical candidates, without an eigenvalue or infinite tail proof.

[Measurements](measure304.json) were hashed before joining the level key to the [predictions](design304.json). [Results](score304.json) include every reading. Peak fitting residual was below 1.32 × 10⁻¹⁰. Kernel and fast evaluation checks were below 1.01 × 10⁻¹¹ and 1.56 × 10⁻¹⁵. Basis error was below 2.25 × 10⁻¹⁴. The maximum orbit and angular differences across grids were below 9.23 × 10⁻¹⁰ and 3.45 × 10⁻⁹. The direct comparator's worst forecast error was below 2.32 × 10⁻⁹. The enumerator and the independent formulas agreed to 3.56 × 10⁻¹⁵. The controls test model separation on supplied alternatives, transfer to new measurements and binding. They do not establish that the hypothetical split assignments solve the automorphic equations.

OpenCode Go used opencode-go/deepseek-v4.1-flash for two text explorations, two assignments and two fresh reviews. Worker references 28f83a2e0cdc721c59fc, 2a6d5e612dae421c8877, f4dd06b2d3571c8e0054, 262c9a3502f3bcf0704d, 977a006ac138b689e02a and 88d35208e2405a960c31 had zero helpers. No new measurements were provided to workers. I rejected reasoning that replaced weighted Hecke responses with pure phases or treated the random sign as observed before averaging. I independently verified the local expansion, conditional expectation and cycle identity.

Run in the study directory on managed disk scratch, with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0 and DejaVu Sans.

    bash ../compass_cpu.sh -O -W error guard304.py design --check
    bash ../compass_cpu.sh -O -W error guard304.py measure --check
    bash ../compass_cpu.sh -O -W error verify304.py --check
    bash ../compass_cpu.sh -O -W error plot304.py --check

Original wall seconds were 5.11 for design including input loading and search, 132.43 for fits and folded measurements, 0.38 for scoring and 1.12 for plotting. Peak RSS across original stages was 182,000 KiB. Each numerical job used a reduced-priority single thread. Replay was byte-identical in 2.93, 107.32, 0.38 and 0.98 seconds respectively. Prior scans, prior gas reconstruction, environment, review and Git costs are outside these timings. No speedup claim.

Carrier: software_orbit
Geometry: angular shell signatures and a sum of squares over paired prime differences
Tape-native loop: replay sealed predictions and independent folded projections
Repro: bash ../compass_cpu.sh -O -W error verify304.py --check
Hardware dependency: none
