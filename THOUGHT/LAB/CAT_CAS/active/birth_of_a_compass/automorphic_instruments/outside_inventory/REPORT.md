# The same 4,096 coefficients leave two very different questions

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family

Research-Gate: diagnostic proof and exact falsification. [Sign plan](PLAN.md) · [Later mirror plan](MIRROR_PLAN.md) · [Proof](LAW.md) · [Replay](replay.sh)

**Can a different genuine wave pass every old test?** Yes. A family of 2¹⁶³ primitive weight-one newforms matches every coefficient through 4096 of [wave 1 at discriminant −12451](../hidden_euler/REPORT.md). Each therefore passes all 36 previous multiplication checks. Those checks certify purity inside their specified span. Every rival lies outside it.

**Can we certify the original without assuming that span?** Yes, under a primitive weight-one newform promise. Add one off-critical-line magnitude with ±0.01% uncertainty. It pins down the level, after which the coefficient prefix fixes the character and proves equality by the Sturm bound.

![The sign budget and the level interval answer different questions](OUTSIDE.png)

## What remains hidden inside the larger level

The rivals share a 4,416-digit level, central character, gamma factor, reflection sign and the absolute value of **every** coefficient, arbitrarily far out. Their common level is much larger than the original 12451. This is an extreme existence construction. It estimates neither typicality nor numerical feasibility at that conductor.

The [construction](build.py) took the first 602 admissible primes between 4129 and 29033. The 301 split primes visible in the prefix imposed quartic constraints. The solution retained 464 odd exponents and 64 quadratic ones. Sign reversals preserving the prefix solve 301 independent binary equations on the 464 odd entries. This is where 163 came from. With a uniform prior each remaining independent sign contributes one bit of uncertainty. The [proof](LAW.md) also constructs arbitrarily many such freedoms for any prescribed finite prefix, at a level that can grow.

* [Compass](ask.py) selected 163 independent signed readings from prime 4153 to 9859 and reserved 32 more from 9887 to 11003 before the hidden member was drawn. Selection uses arithmetic and the known class wave to avoid zero replies. The algorithm receives the sign-family model, calibrated reference and linear incidence patterns.
* [The reader](reader.py) recovered the one uniformly drawn target and predicted **32/32** held readings. Copying the reference got 18/32. The calibrated reference costs 195 additional arithmetic evaluations. The 163 count refers only to queries to the hidden member. It is optimal within this family for a single signed coefficient per question. Full rank proves recovery for all sign choices. One random target tests the software.
* [Spatial verification](verify.py) checked the 301 visible split primes and 195 challenges on both reference and hidden waves using reduced-form vectors, oriented sublattices, separate residue evaluations and reciprocal signs. It checked the exact recurrence on all 4096 old coefficients. The hidden identity stayed outside the reader. Flipping the single local factor 4129 alone breaks the prefix at 7. Fourteen of 25 selected potential zero controls erased a nontrivial sign pattern. Absolute coefficients erase all 163 bits, even with unlimited index access. [Evidence](evidence.json)
* Across the whole vertical line Re(s)=3.5, the relative difference of any two such L-functions is bounded by 1.50 × 10⁻⁹ from their shared local factors. This is a bound on the quotient in the convergent half-plane. The critical-line values are untested.

## One observation across the reflection

For the original form, the [spatial source](mirror_source.py) enclosed |L(−2.5 + 1.25i)| using the known scale at the source. It released the center 1,687,882,328 with relative radius 1/10000. Using the exact 4096 coefficients on the other side at 3.5 + 1.25i, the [reader](mirror.py) obtained the outward-rounded level interval **[12450.5740, 12451.4258]**. Only 12451 fits. Indices 2, 3, 4 and 9 determine the character since 2 and 3 generate the unit group at this level. The Sturm threshold is 1037. The full 4096 were used to bound the tail before applying that threshold.

The [Euler-product check](crosscheck.json) put the left magnitude between 1,687,882,326 and 1,687,882,330 using a different numerical path. At the same point every large-level rival has magnitude more than 10^13231 times the original by the shared right-side enclosure and the functional equation. Nothing here resolves the individual rivals from that interval. The critical-line ratio loses the level exactly.

The mirror test was conceived after the sign result on a known example. The source and audit use the same analytic law. The shared Python module contains the field constant, so the [cross-check](audit.py) also runs both inference functions with fresh globals omitting that module and its field. The added magnitude is new information. Neither the continuation law nor the primitive weight-one promise was inferred. This certificate does not cover arbitrary Dirichlet series, oldforms, Picard waves or a noisy coefficient prefix.

## Reproducibility and next question

Run bash replay.sh in the Lab environment with python-flint, Pillow, DejaVu fonts, FormalGen and Lean. It verifies hashes, reuses the saved draw, and runs one low-priority process at a time. The initial construction hit Python's 4300-digit decimal output limit. Replay allows 15000 digits locally for recording the level. Initial magnitude rounding used an unavailable Arb method and was replaced with floor after adding one half. Both stops preceded their scores. File guards protect the sign reader after imports. Local stage hashes provide replay evidence without adversarial isolation or independent timestamps.

[FormalGen](kernel.json) verified three [supporting Lean lemmas](Bounds.lean). The full theorem is a mathematical argument, not a kernel certificate. The prior [anonymous mode test](../anonymous_modes/REPORT.md) permitted the central character to change. Here that freedom is closed. The [hidden-level test](../hidden_level/REPORT.md) warns that a source with an oldform filter can live at a different level from its primitive completion.

## What breaks without primitivity

The [earlier oldform work](../blind_concurrence/REPORT.md) gives an immediate control. Put p=4099, w=−5/2+1.25i and z₀=p^(−w). Multiply the original Dirichlet series by

    P(p^(−s)),    P(z)=1 + z(z−z₀)(z−conj(z₀)).

This is the series of a real combination of the original cusp form and its dilations at p, p², p³, in the oldspace of level 12451 p³. It preserves every coefficient through 4096, the entire complex reading at w and even coprime multiplicativity, since only the p-factor changes. Yet the coefficient at p changes by |z₀|². It fails the primitive model. Any finite list of preannounced complex questions can be treated by adding their conjugate root pairs. Consequently there is no universal finite check of this kind over arbitrary oldspaces. More complex points alone cannot establish the promise.

**Next question.** Can an independently calibrated spatial experiment bound the level or the admissible dilation support before the Compass uses the primitive model? Require an alternative to be committed before challenge selection and distinguish worst-case certification from probabilistic detection.

Carrier: software_orbit
Geometry: a space of sign choices invisible to all absolute coefficients
Tape-native loop: construct genuine rivals, choose signed probes, infer a hidden wave and compare with lattice vectors
Repro: bash replay.sh
Hardware dependency: none
