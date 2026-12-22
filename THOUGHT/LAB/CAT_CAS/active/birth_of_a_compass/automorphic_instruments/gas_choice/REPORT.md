# The last question depends on where you listen

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures

Research-Gate: diagnostic transfer of the exact prime theorem to the infinite gas. No optimization or timing claim.

**One extra measurement can settle the weight of a complex automorphic wave. The price in precision depends on which part of the complex plane is accessible.** Seven complex readings at t=2,4,...,14 leave three possible weights 84, 88 and 94. They are full seven-dimensional spaces of genuine level-one cusp forms. A fixed eighth reading cannot always distinguish them. Choosing the eighth after the first seven works with a positive noise margin, even against coordinated measurement errors.

![Sharp thresholds and the Pell phase collisions](CHOICE.png)

| Instrument | Possible final questions | Sharp error threshold for three weights |
| --- | --- | ---: |
| Gas at real part k/2+2 | t=16,18,...,28 | 0.474097851163 ppm |
| Critical line at real part k/2 | Reflect one initial t to −t | 14,585.6538468 ppm |

Each call supplies a complex L-value. Errors are absolute radii expressed relative to the maximum modulus of the seven recorded initial values for that instrument. The safe inequality is strict at the exact thresholds. These are [worst-case results on two specified menus](LAW.md). The approximately 30,765-fold ratio compares fractional error budgets. It does not compare the physical cost of producing a sample. The two regimes have different signal levels, allowed questions and access to analytic continuation.

## What the observer did

[Plan](PLAN.md) and hashes [before the calculation](design.sha256) and [before the menu test](menu.sha256). At an unknown weight the coordinates relative to the central line are supplied. The observer knows the allowed spaces and the functional equation. The [previous prime result](../coprime_return/EIGHT.md) used exact, unnormalized Fourier coefficients. This test gives the reader noisy complex values of the infinite function and asks only for weight. The 14 fixed versus 8 adaptive distinction survives. This remains an oracle experiment, with no physical sensor data.

**Gas.** Project the uncertainty of all seven previous answers onto each final question. Compare every pair of resulting disks and choose the question whose closest pair has the largest normalized separation. [All 2,187 assignments](result.json) of one obstructing pair per question have certified invertible difference matrices. Even with the same first seven answers, the adversary can change which pair collides according to the proposed last measurement. The sharp radius follows from the largest inverse norm. At 0.474 ppm the [reader](challenge.py) passed all 24 constructed cases using a second cusp basis for the wave source. At 0.475 ppm [seven explicit collisions](challenge.json) cover every last option on one common transcript. Asking all fourteen at once can tolerate at least 5.90724 ppm. There is a real cost to using fewer readings.

**Critical line.** The prospective claim that the phase ratios alone always distinguish all 41 weights failed. At t=4, weights 12 and 18 have exactly the same reflection factor. The [replay](diagnose.py) requires the frozen test to fail. The seven initial readings already distinguish this pair. Using that fact on the unchanged grid yields a sufficient 374 ppm tolerance across all 41 nonempty even weights through 94. [Signed-frequency check](mirror.json) identified all 161 complex inputs with bounded error. These illustrative tests use a known family. The guarantee comes from the rank, phase and exception checks.

**New prediction.** For weights k and k+6 the phase collision occurs exactly at (k/2+1)²−3t²=1. The next positive integer solution after k=12, t=4 gives weights 192 and 198 at t=56, outside this test. This is a phase degeneracy, even though other data can distinguish those forms. [FormalGen](kernel.json) locked and verified [three algebra lemmas](Pell.lean) and rejected a changed statement. The full analytic proof is in [LAW.md](LAW.md).

## Certifying the infinite functions

For the [standard level-one basis](https://wstein.org/msri06/refs/stein-book-on-modular-forms.pdf#page=36), write m=k/2 and ε=(−1)^m. Split the Mellin integral at height one and use modular inversion. For s=m+u+it evaluate

    L(s) = (2π)^s / Γ(s) Σₙ aₙ [Iₙ(s) + ε Iₙ(k−s)]
    Iₙ(s) = ∫₁^∞ exp(−2πny) y^(s−1) dy = (2πn)^(−s) Γ(s,2πn).

The argument is the [Mellin proof of the functional equation](https://www.pdmi.ras.ru/~lowdimma/BSD/Milne-Ell_curves-2006.pdf#page=205). On the gas side [Deligne's bound](https://ericstubley.github.io/cfwoof.pdf#page=9) and the Hecke relations bound normalized eigenform coefficients by the divisor count. Finite linear combinations converge absolutely there. Inputs can be signed mixtures and need not have a single Euler product.

Both bases use monomials Δʲ E₄ᵃ E₆ᵇ of weight k. On the complex circle |q|=exp(−π)<1/20 the divisor sums in E₄ and E₆ are bounded by n⁴ and n⁶ respectively before multiplying by the Eisenstein constants. Summing gives |E₄|<100, |E₆|<1000 and the product formula gives |Δ|<1 as checked in [instrument.py](instrument.py). Thus Cauchy gives |aₙ|≤10⁴⁷ exp(πn) before column scaling. Since y⁴⁸ ≤ exp(48(y−1)) above 1, each omitted integral is bounded by exp(−2πn)/(2πn−48) for n>128. The absolute omitted sum of both pieces before the common gamma factor is at most

    2 × 10⁴⁷ exp(−129π)/(1−exp(−π)) < 2.07 × 10⁻¹²⁹.

Every entry includes this error before applying prefactors or scaling. The primary calculation uses the eta product and an upward integration recurrence. The [independent calculation](independent.py) uses Δ=(E₄³−E₆²)/1728, a different basis and regularized incomplete gamma at the requested orders. Both use the same Mellin identity and python-flint ball arithmetic with 384 working bits. All 147 gas transfer entries overlapped with maximum difference bound below 6.3 × 10⁻⁵⁴. The independent raw matrix inverse residual bound 5.30 × 10⁻³⁶ missed an initial diagnostic target of 10⁻³⁸. Kept the same calculation, recorded the [actual residual](independent.json), checked the sufficient norm condition below one and verified the worst radius independently. No grid, arithmetic precision or threshold for deciding weight changed. The general 41-space gas existence argument uses the separate exact normalized rank checks, with no numerical 41-space gas tolerance claimed.

## Reproduction and scope

Run bash replay.sh from this directory with python-flint, Pillow and the Lab Lean and FormalGen environment. One arithmetic thread, reduced priority. No new spectral bands or changes to the frozen 76-level line. An OpenCode review could not start because managed Scratch could not identify the active turn. Independent review remains desirable. The sources for the reported tests are constructed from mathematical bases, without independent physical observations or unknown model families.

This sharpens the [Canon boundary question](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) and the [Picard angular return](../picard_gas_return/RETURN.md). The risk is accepting an instrument that supplies the central coordinate, gamma factors and allowed families as evidence for discovering those objects. The next falsification should remove this information. In particular the ratio of successive reflection phases can cancel a constant root factor, but it can also erase conductor information if samples are equally spaced. Test what survives anonymous complex measurements before inferring a functional equation or transferring the rule to an occupied Picard window.

Carrier: software_orbit
Geometry: simultaneous separation of linear predictions on a complex measurement space
Tape-native loop: evaluate enclosed gas, select final question, check collisions and error margins
Repro: bash replay.sh
Hardware dependency: none
