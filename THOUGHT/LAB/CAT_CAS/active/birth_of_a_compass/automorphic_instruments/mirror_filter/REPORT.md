# What the odd coefficients know about the missing prime

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet

Research-Gate: diagnostic theorem and fixed transfer, followed by separate algebraic and analytic checks. No optimization or novelty claim.

**The Compass recovered the first missing Euler factor on every one of 110 weight-two eigenforms after prime 2 and every even coefficient were withheld.** The same information reached the critical line. Across these forms the short interval from the center to height 1.25 contains exactly 30 central zeros and 14 at positive height, all simple. Each embedding counts separately.

![Critical line interval by level](ZEROS.png)

## The step that made the difference

In the [last experiment](../anonymous_modes/REPORT.md), genuine twists at huge conductor could rewrite an entire prime column. This time we fixed the small prime level and trivial central character, used complete cusp spaces and independently checked the dimensions. Another assumption changed too. The reader had access to enough good-prime trace data to reconstruct the response at reciprocal heights very accurately. These results isolate a sufficient package of constraints. They do not attribute the change to level alone.

Take the wave with all even terms missing. Try weighted copies at heights t, t/2, t/3, t/4 and t/5. Find the combination whose derivatives obey reflection. The correct combination emerged as

    D(t) − (a₂/2) D(t/2) + (1/2) D(t/4).

**The amount of correction is the missing information.** The middle weight gives the missing coefficient itself. At level 163 one wave has a₂=0. The final term still identifies a second-order correction. Both the reflection sign and the sign of the missing level coefficient were tested independently. For all 110 waves just one of four sign pairs survived and both signs agreed.

The [proof](LAW.md) shows why the inverse scales are forced even in an unbounded dictionary of finite integer dilations. For a real primitive eigenwave, reverse any finite product of erased good Euler factors to restore reflection. Any other finite one-sided correction achieving exact reflection must be a scalar multiple. This proof uses a global identity. The numerical reader tested a fixed five-scale dictionary with six derivatives of the forbidden parity. It knew the weight, level, reflection template, visible Hecke rules and the options ±1 at the level. It was not given the filter coefficients, support or signs. It did not discover modularity from an arbitrary signal.

## Two meanings of enough data

| Prime level | Dimension d | Rank using 3 alone | Last odd index needed for a₂ | Central zeros | Additional zeros through 1.25 |
|---|---:|---:|---:|---:|---:|
| 151 | 12 | 10 | 23 | 3 | 1 |
| 157 | 12 | 12 | 23 | 5 | 1 |
| 163 | 13 | 13 | 25 | 6 | 1 |
| 167 | 14 | 14 | 27 | 2 | 2 |
| 173 | 14 | 14 | 27 | 4 | 1 |
| 179 | 15 | 15 | 29 | 3 | 3 |
| 181 | 14 | 14 | 27 | 5 | 1 |
| 191 | 16 | 15 | 31 | 2 | 4 |

**Calibration.** 18,040 exact integer moments across the eight spaces, including 162 odd good primes through 971 per level. No even index, no multiple of N and no target operator. Repeated powers of the visible generator can contain large odd arithmetic indices. This is a rich input. The forecast recovered T₂, T₄, U_N and the sign in the rational Hecke algebra. Determinant paths checked all four. Merel operators on the opposite sector independently checked T₂ and T₄. The reader, source and checks run in the same repository and share the classical theory.

**Using a calibrated space.** For any complex mixture in one of these spaces, the first d odd coefficients, including the first coefficient, determine the entire wave. All d enter the unique linear formula for a₂ with nonzero coefficients. Removing even one of those d leaves two admissible mixtures giving different answers. With the initial odd prefix as the sensor, d is therefore sharp. Every shorter prefix has an explicit [rational witness](prefix.json). A different menu of measurements can change the cost. The maximum amplification of absolute coordinate errors is the sum of the absolute reconstruction weights. It ranges from about 8.87 to 123 in this cohort. Exact identifiability and conditioning are separate.

For **every odd prime N**, odd indices through N−4 suffice for the entire weight-two trivial-character space, by a genus bound on the depleted form and a Fricke argument. The smaller threshold 2d−1 was verified for the eight spaces only.

## A real test of whether a new question helps

At level 151 three normalized eigenforms have a₃=2 and positive reflection sign. Any record from powers of 3, even an infinite one, is identical. Their a₂ values are the three roots of x³−5x+3, approximately −2.490864, 0.656620 and 1.834243. All three a₅ values are distinct. Even a perfect reanalysis of the old record cannot replace this extra observation. At level 191 a second pair has a₃=−1 and negative sign, yet a₂ takes the two roots of x²+x−1. Prime 5 separates that pair too. The rank test on 3 and the search for 5 used the already calibrated operators. These are exact retrospective witnesses.

## What reached the critical line

![Independent complex checks before and after rotation](AXES.png)

In the arithmetic convention the center is s=1. At 1+1.25i the full completed values must lie on orthogonal axes according to the sign. Placing a wrong amplitude along the correct axis would also pass that geometric test. Independent spatial integration therefore checked the full complex values. Both the direct forecast and the map from odd coordinates agreed within 1.26·10⁻²¹, including bounds for the tails. Omitting the even terms in the upper integral changed every value, with minimum separation above 0.0101.

Winding rank agreed with 80 nonvanishings at the center. The other 30 derivatives have absolute value exceeding 0.487. Endpoint signs suggested 14 further crossings. An interval cover of all 110 segments, using 200 interval evaluations including subdivisions, ruled out extra pairs. All 14 brackets have width below 10⁻⁹. Independent incomplete gamma evaluation verified both ends of every bracket. The first positive height across the panel is about 0.45050049 at level 191. Omitting the even terms gave the wrong endpoint sign for nine of the fourteen. This is a short segment on the line. No zero-free region away from the line, new zero discovery or general Riemann hypothesis claim follows.

## Reproduction and scope

[Plan](PLAN.md) · [Mathematics](LAW.md) · [Interval and access audit](EVIDENCE.md) · [Exact checks](grade.json) · [Sharp prefixes](sharp.json) · [Complex checks](mellin.json) · [Brackets](confirmed.json) · [Lean receipt](kernel.json)

Run **bash replay.sh** here with the Lab environment, python-flint 0.9.0, Pillow, DejaVu Sans and FormalGen with Lean. The first reader stopped when Arb general powers on an interval straddling zero gave nonfinite values. Repeated integer multiplication fixed this at the same precision. The first independent complex checker transposed an already transposed Vandermonde system and failed to recover signs. The corrected checker used the existing row order. Both original source hashes are replayed in memory. No forecast changed after the held-out paths opened. FormalGen verified three algebraic steps only. OpenCode review could not start because managed Scratch could not attribute the active turn.

**Next global question.** The controller still received weight, conductor and the integer dilation menu. Remove the supplied reflection center and challenge two competing completions at once. An unseen shift of the center can trade against the location of the filter. First prove what fixes that ambiguity for a primitive wave. Then test it on a new system with a genuinely independent source. Keep the distinction between detecting a filter and certifying the existence of its parent wave.

Carrier: software_orbit
Geometry: null directions of forbidden reflection derivatives in the reciprocal dilations
Tape-native loop: withhold every even coefficient and level multiple, recover a filter, grade against path operators
Repro: bash replay.sh
Hardware dependency: none
