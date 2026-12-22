# What the mean wave forgets

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion

Research-Gate: diagnostic mathematical reconstruction and post-test theorem. No optimization.

**The missing quantity is the squared half-difference of the two reflected prime weights.** Both powers were reconstructed as unrelated variables from spatial inversion. Of 343 integer quadratics only c(p²)=c(p)²−1 survived the first three occupied Picard windows. On four more, all 32 oriented intervals were compatible, 24 within 0.03. All 32 rejected increasing the predicted square by one. This recovers a known law in a prescribed family.

![Paired and averaged spatial estimates](SQUARE.png)

## What changed

[The previous acquisition](../picard_direction/ACQUISITION.md) used that square law in both normalization and continuation. Here the [mask](input.py) removes every row whose norm is divisible by the target norm before the observer runs. For split primes this removes both orientations together. The odd and even spatial systems are solved separately. No product relation enters [either reconstruction](recover.py). Their masked spatial intervals overlapped all 3,262 archived comparison intervals across the 35 masks, counting repetitions. For 1,998 the entire interval difference was inside ±0.03. These checks compare enclosures of the same underlying data.

To identify a pure branch the [next stage](branch.py) supplies coprime multiplicativity, a two-branch model and a sign convention. For two distinct retained split primes u,v with |uv|≤22 choose the largest lower bound on |W(u)W(v)| from a fixed menu and compute

    d² = (C(uv)−C(u)C(v))/(W(u)W(v)),    d>0.
    c(p) = C(p)+d W(p),    c(p²) = C(p²)+d W(p²).

Here C and W are the even and odd charts. The same d occurs twice. We ignore interval correlations when testing the law, which can widen the discrepancy. [Fit](infer.py) considers every polynomial a+bx+cx² with each integer from −3 to 3. The [unique survivor](law.json) was saved before running the last four through this stage. The [plan](PLAN.md) preceded computation. The full spatial solves used the same code and were computed before grading. These are local hash records, without external time attestation.

| Norm | Held orientation rows | Entire residual inside ±0.03 | Mean alone rejects law |
|---|---:|---:|---:|
| 2 | 4 | 4 | 0 |
| 5 | 8 | 6 | 8 |
| 9 | 4 | 4 | 0 |
| 13 | 8 | 8 | 8 |
| 17 | 8 | 2 | 8 |

[Validation](validation.json) includes the eight wide cases. At norm 5 the fifth window leaves a wide coprime scale. At norm 17 the square is near the spatial resolution limit. These are observations about these interval calculations. They supply no lower bound for another observer.

## Which question needs the missing component?

For the two branches x±=C(p)±d W(p), the average of the two predicted squares is C(p)²−1+d²W(p)². This follows by expansion. Thus averaging and taking the second step of the recurrence fail to commute by exactly the variance of the branch weights. The even-only discrepancy was strictly positive in **12 of 12 distinct split-prime cases**, each counted in two orientations. The lower endpoints exceed 0.0607. All included zero after subtracting d²W(p)². The two self-conjugate prime classes have W=0, as predicted. An additional post-test [scale-free comparison](finite.json) W(p²)−2 C(p)W(p) contained zero on all twelve, eleven inside ±0.03.

For predicting the averaged square one can retain the variance and discard the sign. Predicting the oriented first weight needs a sign unless the gap is zero. This answers one specific version of [Compass research's question about what to preserve](../../../../../_refactor/handoffs/COMPASS-20261222144036.md). It also implements the [Canon's boundary question](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md). The two channels lose different information depending on the requested prediction. No new physical entropy law follows.

## A route to the infinite question

[Finite rigidity](RIGIDITY.md) gives sufficient exact first-layer tests for the full local tower. For primes of modulus above 22 the required base indices all have modulus at most 22. The shifted indices pm grow with p. For the smaller primes the sufficient radius is much larger. The tests certify an assumed matrix action on an entire wave, including its invisible multiples. A higher-level counterexample defeats the inference if full level is silently dropped.

Next, challenge **the level assumption itself**. Give the observer data from an unfamiliar automorphic system with an independently checkable level and include a genuine oldform alternative invisible to the first layer. Require it to select a separating spatial transformation or abstain before the level is opened. Repeating the same square fit at more centers would leave that assumption untouched.

## Computational scope

The [seven occupied windows](../picard_registration/REPORT.md) use existing upper-half-space data. These are genuine mathematical spectra with supplied group, centers, parity, normalization and prior growth bounds. The upstream [partner construction](../picard_transport/TRANSPORT.md) uses Hecke theory. Unit odd normalization can itself constrain an erased row. Masks share input spectra, and other masks could expose a target. A fresh sequential child for each mask inherits only geometry and centers from the solver parent. Its Python audit hook denies all file opens except its own mask, result and replay comparison. The calibration process reads only its own mask and stage-specific spatial outputs. The common mask file contains retained rows for all seven. The law selector reads only the first three centers' calibrated rows. Guards test a denied read. They provide code-level provenance, no adversarial sandbox. This is a retrospective test of a deduction, with neither independent training data nor blind discovery of the full arithmetic model.

Use the [real bases](../picard_pair/PAIR.md) on 300 octant sites at each of two heights. Inversion sends (u,v,y) to (−u,v,y)/(u²+v²+y²). The odd basis reverses sign and the even one stays fixed. For each parity treat the deleted entries and **all** entries from beyond 22 through radius 27 as free. With |aₘ|≤10000|m| as a supplied conservative bound, charge both tails by shell j≥27 with at most (j+1)² octant indices, basis bound 2 and the shifted Bessel estimate in [the proof](RIGIDITY.md) with 66 replacing 65 and angle 1.01. If A b = r with known terms and tails in r, choose a point matrix P from regularized normal equations on the midpoint with diagonal addition 10⁻³². Intersect four times with P r + (I−P A)b using ball arithmetic. Every solution survives for any P.

For K*(x) the program uses the modified Bessel equation through Taylor degree 160 around a nearest integer. The derivative at the center is the negative real part of the scaled order 1+ir kernel. On a complex radius-two disk centered at j≥4 the defining integral gives an absolute bound 10⁴⁶. At distance ≤0.51 the remainder is below 10⁻⁴⁷ by Cauchy. For x>155 use 10⁴⁶ exp(−x). Spectral motion over ±10⁻¹⁰ uses the shifted integral, with derivative bound exp(66α−v)(α√(π/(2v))+1/v) for v=x sin α. Six independent direct function evaluations per center check overlap. The proof uses the same kernel for the normalization check. Outward JSON units are 10⁻¹⁶.

Run [replay.sh](replay.sh) with python-flint 0.9, Pillow, DejaVu, and the Lab FormalGen environment. One low-priority computation at a time. Replay checks the parent record hashes, spatial, fit and comparison results, proof constants, [three Lean lemmas](Origin.lean) and chart. It does not reprove the upstream spectral inclusions.

Carrier: software_orbit
Geometry: two reflection sectors and prime power transport
Tape-native loop: delete both orientations, reconstruct by inversion, fit on three, test on four
Repro: bash replay.sh
Hardware dependency: none
