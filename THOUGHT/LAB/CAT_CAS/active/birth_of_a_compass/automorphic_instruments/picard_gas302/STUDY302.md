# Study 302. Global compatibility from angular gas measurements

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements

Research-Gate: diagnostic prospective holdout on one new band, no optimization or promotion.

**18/18 fresh numerical candidates passed.** The Compass rediscovered a shared arithmetic constraint from complex samples of a filtered angular gas. It predicted **108/108 withheld shell coefficients** on 65.85 ≤ r < 67.35, including the first transfer to n=12. Both reconstructions agree within 4.25 × 10⁻⁹ of every prediction. These are 18 correlated levels with six checks each. The direct algebraic comparator tied. No advantage in accuracy or speed is claimed.

![Gas forecasts, errors and controls](GAS302.png)

## Discovery before scoring

The [design](PLAN302.md) and acquisition code were frozen in 42ef25563. The [knowledge graph lead](../../../../../_refactor/handoffs/PRIMONSWARM-20261222041722.md) identifies Study 301 as the source of the 16 calibration centers. The [Compass board warning](../../../../../_refactor/handoffs/COMPASS-20261222041837.md) about questions with predetermined answers motivated explicitly removing whole frequencies. The test measures extrapolation using structure. The missing coefficients cannot be extracted by simply resolving the supplied spectrum.

On the 16 calibration spectra at angular index 4, the [reader](learn302.py) found **one of 625** integer cubic rules and **three of 29,524** quartic relations within 10⁻⁵. The nearest rejected residuals were 0.4707 and 0.0301. The cubic coefficients were (−2,1,1,1). The quartics express equality among three products, so only two are independent. Two involve the missing pair. Both were used at once. Cyclically shifting the calibration column at norm 377 broke one of the two, as required. The surviving path never uses 377. The sham still permits prediction by that path.

The [forecasts](pred302.json), samples, reader, independent instrument and scoring code were committed in 8bc56c2b7 before starting search B. The first and second scans each returned 18 candidates with a unique match for every point, maximum Δr < 2.25 × 10⁻¹¹. The largest checked residual was 3.50 × 10⁻¹⁰ or less. [Scoring](score302.json) includes all union members. Neither scan proves completeness or existence.

| Missing norm | Why it matters | Worst absolute error n=4 | n=12 |
|---|---|---:|---:|
| 493 = 17 × 29 | Pair inferred by two paths | 2.55 × 10⁻⁹ | 2.25 × 10⁻⁹ |
| 1105 = 5 × 13 × 17 | Triple seen only in calibration | 2.04 × 10⁻⁹ | 9.57 × 10⁻¹⁰ |
| 2465 = 5 × 17 × 29 | New triple requiring the inferred pair | 6.74 × 10⁻¹⁰ | 4.25 × 10⁻⁹ |

Errors rounded up. The fixed limit was 10⁻⁴ and the largest A/B spread was below 2.30 × 10⁻⁹. The factorized singleton product passed 0/18 levels. Cyclic misbinding within channel passed 0/18. Direct substitution of the two-branch formula passed 18/18, within 3.78 × 10⁻¹⁵ of the learner. The discovery is recovery of the rule from a supplied grammar without providing its coefficients. The search space is deliberately restricted.

**Independent sign audit.** The six angular cross signs on each of 36 packets agreed with the separately reconstructed odd direction, 216/216 including the predicted pair. The weakest absolute inferred dᵢdⱼ was above 0.005. The auditor supplied the phase dictionary after prediction. The learner never saw an odd coefficient. These are dependent signs, with at most three independent relative signs per level.

## Leakage boundary

* The [observation process](observe302.py) reads only the public list of 16 old centers as data, reconstructs calibration fits and scans a separate band. Calibration includes 493 and 1105. The fresh supports contain no multiple of any target. All support terms have at most two distinct prime factors and no square factors. Even the largest fresh input norm, 397, lies below 493. The sampler uses no multiplication of lower coefficients to fill higher ones.
* The learner gets [shuffled complex traces](packet302.json), angular indices, sampling coordinates, known norm dictionary, four prime addresses, target addresses and partition grammar. It sees 192 samples per spectrum, 3,072 in calibration and 6,912 on fresh candidates. Both phase condition numbers were below four and the maximum complex fit residual was below 6.4 × 10⁻¹⁵. This experiment assumes high precision.
* The [guard](guard302.py) recorded only its own source, learner code and packet as Lab inputs during inference. Six prohibited read attempts were denied including prior results, binding key and reference. This checks Python file events only. Shuffling is cosmetic protection since the reproducible seed is public. The second reader independently searches without the packet, predictions or A centers. The A target re-evaluation happens at grading.
* The frequency mask acts on the observable. The measured coefficients themselves come from a shared spatial problem. Norm 493 is inside the underlying cosine basis. The wave solver retained that coefficient. The [second fit](reference302.py) has different grids and locations but shares the geometry and numerical library. Higher targets come from folded spatial quadrature on both grids.

## How the instrument works

The angular convention follows [Hartnoll and Yang, §§5.1–5.2](https://arxiv.org/pdf/2507.08788#page=22), normalized by the Gaussian unit sum. In [Study 286](../one_digit/STUDY286.md) the symmetric even partner has Fourier coefficients C(z) that average two reflected Hecke branches. Under this model a coherent gas chooses one branch for the entire product and averages the two resulting series. A product of independent local averages erases correlations. The even sum need not itself admit an Euler product.

Write N=|z|². At angular index n divisible by four, the measurement is a finite filtered Dirichlet sum

    Zₙ(s) = Σ_N Fₙ(N) N^(−s/2)
    Fₙ(N) = Σ_{z mod units, |z|²=N} C(z) exp(−in arg z).

A generic conjugate pair contributes 2 C(z) cos(n arg z). Axis and diagonal orbits count once. The sensor sums directly over the even fit. No branch relation is used to synthesize a mixed term. The time variable t in s=2.25+it gives a complex signal even though the grouped shell coefficients are real. The reader knows the logarithmic frequencies and inverts a real least squares system on stacked real and imaginary components. This is a favorable, overdetermined instrument. Giving it the basis is significant prior information.

## Why angular correlations carry the pairing

This explanation uses the paired model, separately from the enumerator. At split prime p of rational norm i let the local weights be μᵢ±dᵢ in one fixed orientation. Set xᵢ=2μᵢ cos(nθᵢ), yᵢ=2dᵢ sin(nθᵢ) for θᵢ=arg p. A single branch contributes xᵢ−i yᵢ or its conjugate to shell i. For distinct rational prime norms the even average therefore obeys

    Fᵢ = xᵢ
    Rᵢⱼ = Fᵢⱼ − Fᵢ Fⱼ = −yᵢ yⱼ
    R₁₂ R₃₄ = R₁₃ R₂₄ = R₁₄ R₂₃
    Fᵢⱼₖ = Fᵢ Fⱼₖ + Fⱼ Fᵢₖ + Fₖ Fᵢⱼ − 2 Fᵢ Fⱼ Fₖ.

Here subscripts label factors of a square-free norm. There is no complex conjugation between the factors of a single branch. This explains the **minus sign** in the residual. For a chosen angular channel the two independent equations for R₃₄ require R₁₂ ≠ 0. A small denominator can amplify errors. The direct comparator averages the two paths before dividing. The learner instead searches integer relations in the uncentered data. It gets no sine factors. After sealing, the auditor compares the sign of −Rᵢⱼ/(4 sin(nθᵢ) sin(nθⱼ)) with the product of two odd spatial coefficients. All signs use p in {2+i, 3+2i, 4+i, 5+2i}. A simultaneous exchange changes every y sign and preserves every average. At n=0 all y vanish, so even exact knowledge of every such square-free shell loses the pairing.

A deeper implication is that the four-prime product expansion contains the term y₁ y₂ y₃ y₄. It can be written as any of the three products of disjoint residuals. The consistency of those paths gives a check before measuring a four-prime shell. The four-prime shell itself was **not** measured in this study.

## Scope and falsifiability

Any finite set of filtered measurements leaves unmeasured shells unconstrained without some model. For example one can add a term supported only at 2465 to an unrestricted series without changing any fresh input. Even a successful prediction tests the extension chosen by a particular grammar. The algebra also holds for arbitrary coherent conjugate local weights unrelated to a Picard eigenfunction. It cannot by itself distinguish automorphy from that broader class. [Study 301](../picard_tail301/STUDY301.md) addresses a different question with explicit inversion and infinite-tail bounds. Its conclusions cannot be imported to this band.

## A three-branch counterexample and a falsifier

This is an exploratory algebraic consequence after forecasting. Replace a single global equally likely sign by a scalar Z shared across all primes. For each branch use xᵢ−i Z yᵢ. Compare two candidate distributions.

* Z=±1 with equal mass.
* Z=0 with mass 1/2 and Z=±√2 with mass 1/4 each.

Both have first three moments (0,1,0). Every square-free coefficient involving at most three different rational prime norms agrees in this construction, across all angular indices. This includes the calibration inputs and fresh targets of Study 302. The split signs compared with the spatial fit remain the same directions. The proposed alternative is a model of gas moments. It is not claimed to satisfy the automorphic equations.

The fourth moments are 1 and 2. At norm 5 × 13 × 17 × 29 = **32045** the difference is y₁y₂y₃y₄, estimated by the average of the two disjoint residual products that avoid 493. In the common scalar family with unit second moment, E[Z⁴]−1 = E[(Z²−1)²]. Exact equality at zero forces Z²=1 almost surely. A finite-error measurement can only bound deviations and needs a nonzero product. More general hidden-variable models need not obey this deduction.

[Prospective values](four302.json) are computed from the already sealed gas calls. The largest predicted separation is at zero-based packet 20, n=4, r≈66.60668032845. The two-branch value is −1.867294 and the three-branch value is −7.191582. Two estimates of the difference agree within 6 × 10⁻¹¹. The prefix of the four-prime expression also uses the forecast 493. This example was selected by predicted separation. **No measurement at 32045 was performed.**

## Review and replay

The OpenCode Go route used opencode-go/deepseek-v4.1-flash for two explorations, two assignments and two fresh critiques, all with zero helpers. Text only, no held-out records. The worker references are c46cad1f04eeae275e71, 9c2a1f19d70942fa4187, 0cb722057385ef81262c, e7b0b8fb3bb6a6665ad0, 0465d0294bc18883883b and c8e4ad5dc551c5212442. I checked the central-moment expansion, adopted blocked support and misbinding checks, and restricted the interpretation to conditional transfer. Unequal or more numerous branches need not spoil the cubic, as the counterexample shows.

Run in this directory with managed disk scratch, NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0 and DejaVu Sans.

    bash ../compass_cpu.sh -O -W error guard302.py observe --check
    bash ../compass_cpu.sh -O -W error guard302.py learn --check
    bash ../compass_cpu.sh -O -W error guard302.py reference --check
    bash ../compass_cpu.sh -O -W error verify302.py --check
    bash ../compass_cpu.sh -O -W error four302.py --check
    bash ../compass_cpu.sh -O -W error plot302.py --check

Low-priority single-thread jobs took 78.14 s to acquire calibration and fresh observations, 0.57 s to learn, 66.59 s for the second census and targets, and 13.39 s for grading with fresh A quadrature. Peak RSS across original stages was 183,924 KiB. Plot and prospective algebra each took under two seconds. Checks re-create each artifact byte for byte. Replay wall times were 68.32 s, 0.61 s, 76.63 s, 26.23 s, 0.15 s and 1.04 s respectively, with some replay work overlapping other jobs. Setup, Git, supervision and reviews excluded. No runtime comparison.

Carrier: software_orbit
Geometry: angular shell sums and connected arithmetic responses
Tape-native loop: regenerate all blinded calls and independently score the hidden terms
Repro: bash ../compass_cpu.sh -O -W error verify302.py --check
Hardware dependency: none
