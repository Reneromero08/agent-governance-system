# When agreement misleads the Compass

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale

Research-Gate: diagnostic transfer with a failed precision target. [Frozen plan](PLAN.md) · [original score](results.json) · [theorem](LAW.md) · [retrospective check](DIAGNOSIS.md)

**The reader recovered the discrete law on 60 of 60 waves. It failed the requested L-value precision on 20.** The reason matters. It used the original readings to identify the instrument and then discarded their detailed constraints. Those same readings were strong enough to determine the desired answers, conditional on the recovered law.

![A false consensus and the uncertainty of three targets](MASKS.png)

## What was blind

The panel contains four level-one normalized Hecke eigenforms, two each at weights 28 and 30. Each has 15 related versions including the original. These are actual holomorphic cusp forms and real combinations of their dilations. The combinations need not be eigenforms at primes dividing the dilation scale. These are distinct from the [certified odd Picard window](../picard_occupancy/OCCUPANCY.md).

A reader process received shuffled masks for one source per row. It knew the primes, sample heights and uncertainty, the critical line, a scalar reflection grammar, integer bound 512, twelve possible even weights and the local periodicity rule outside the scale. It learned the reflection weight and scale before being allowed the stronger assumption of a normalized level-one eigenform multiplied by a reflected real polynomial on its divisors. Only then did it infer a sign and local polynomial, construct the weight space and identify the eigenline. It received no roster, coefficients, true levels, field, branch, sign or key. The designer knew the families. This tests inference within supplied mathematics. It does not derive the functional equation from first principles or show uniqueness among unrestricted automorphic systems.

[Controller](flow.py) sends earlier replies over pipes to file-guarded reader processes, commits [law decisions](transcript.json) before local questions and [local fits](local.json) before requesting the remaining angles. [Pins](pins.json) bind code and plan. The grader checks the [prediction file](predictions.json) fingerprint before opening labels. These are accidental leakage controls, not containment against hostile code.

## A falsified consensus

Each mask deletes multiples of its prime, then measures three complex values at the critical line, one logarithmic period apart. At primes not dividing a proposed scale D the completed phase must return as predicted. At primes dividing D the reader makes no assumption. This one exception lets the truth survive even when all first four clocks name a different wave.

For sixteen pure signed copies with D=210 or 420, all first twelve readings at 2,3,5,7 were byte-identical to the corresponding undilated records. After those clocks, 25 laws remained. The prime 11 divides none of their candidate scales. It resolved the conflict in every case. This is stronger than a small numerical gap. No query on the original four gases alone can distinguish these copies.

| Rule | Correct | Wrong | Undecided |
|---|---:|---:|---:|
| First label returned | 28 | 32 | 0 |
| First label repeated | 20 | 32 | 8 |
| Plurality of returned labels | 36 | 24 | 0 |
| All unexcused constraints | 60 | 0 | 0 |

The actual five-mask sequence was identical for all 60 records. All 31 nonempty subsets were checked after the run. Either {2,5,7,11} or {3,5,7,11} sufficed for all rows. No subset of three of these five solved even one under this rule. The original adaptive opening showed no savings.

A separate [post-test theorem](LAW.md) answers the [Compass fixed-design question](../../../../../_refactor/handoffs/COMPASS-20261222100531.md) under a worst-case reply model. With primes through 17, bound 512, reliable clocks outside the true scale and arbitrary answers at its prime divisors, a fixed policy needs **six** primes. An adaptive policy needs **three**. After 17 and 13, some prime in {3,5,7,11} divides no surviving scale. [FormalGen and Lean](kernel.json) verified the abstract collision equivalence and the third-prime guarantee. [Coverage](coverage.json) independently checks the finite cases. The three-mask policy has not been tested on new numerical signals. Prime masks differ in implementation cost. The result counts masks, not time or digits.

## The precision failure

There were 900 initial clock readings, 120 additional local readings and 320 inversion readings, 1,340 complex observations in total. Each absolute disk radius was 10⁻¹⁸. The two local points plus the first reading at the chosen clean prime identified the sign and a quadratic local inverse. All 60 determinants contained one, all selected eigenlines matched the independent construction through coefficient 80, and all sibling lines and reversed reflection signs were rejected.

| Required enclosure per row | Passed | Failed |
|---|---:|---:|
| Every divisor coefficient below 10⁻⁸ error | 40 | 20 |
| Full L at 0.37+1.91i below 10⁻⁷ error | 40 | 20 |
| Normalized spatial wave below 10⁻⁷ scaled error | 44 | 16 |

All computed boxes contained the independent values. A box too wide to certify precision counts as a failure. All sixteen D=420 rows missed the complex and spatial budgets. Four negative-sign D=210 rows missed the complex budget too. Even the worst L midpoint missed by about 6.65 × 10⁻⁷. For spatial values the reported normalization is y^(k/2) times the holomorphic wave at z=(0.19+i)/√D and the error divisor is max(1, magnitude).

[Dual analysis](dual.py) examined response matrices only. No additional measurements or refitting. Conditional on the discrete law, any two waves compatible with the original 17 complex readings differ by at most 3.88 × 10⁻¹⁸ per dilation coefficient, 3.00 × 10⁻¹⁷ at the target L-value, and 4.78 × 10⁻¹⁹ at the spatial point. These are bounds on differences, not new predictions.

The angle-only subsystem gives a different answer. For D=420, weight 28, lower T₂ root, negative copy sign, opposite perturbations can hide a change of **0.000377** in the coefficient of 20. Yet the L-value can change by at most **3.83 × 10⁻¹⁷**. The uncertain coefficients move together. Evaluating their individual boxes independently destroys the cancellation. Across all rows the direct angle-only L diameter stays below 1.87 × 10⁻¹⁴ even though sixteen rows admit coefficient witnesses defeating their precision budget. This is the distinction between learning a wave in coordinates and determining one observable of it.

The [Wave 58B board discussion](../../../../../_refactor/handoffs/NEON-20261222102600.md) separates costs by measurement and target. Here we see a related separation on a different instrument. Known deleted primes and critical access are stronger than learning the deletion itself on a right-half-plane contour. These results do not bypass that contour's limits.

## Construction and independent replay

See [derivation](SOURCE.md). The grade interpreter originally stopped at the first failed precision threshold, then mistook a forced zero missing from the sparse list for an omitted parameter. It now counts every miss and restores a zero only when a negative sign forces it at the square center. The post-test enumeration initially added overlapping bits for a redundant reply, corrected to set union before recording coverage. No numerical input, reader, prediction, threshold or trial changed.

Run bash replay.sh here using python-flint 0.9.0, Pillow, DejaVu Sans and FormalGen's Lean 4.35.0. The final checked replay returned zero in 23.48 s with peak 809,640 KiB and reduced priority. A previous wrapper returned 143, so the replay was verified again through exit. OpenCode review was unavailable because managed Scratch could not attribute the automatic turn. The independent formulas use the same ball library.

**Next falsifier.** On an unfamiliar automorphic family, commit the requested observable and allowable error before querying. Ask which original responses already determine it across every surviving law, including rival base spaces. Query again only with an explicit pair that disagrees. Require prospective coverage of the predicted interval. The current diameter result assumes that the discrete model was correctly identified.

Carrier: software_orbit
Geometry: reflection constraints at primes not dividing a candidate scale
Tape-native loop: ask a mask, eliminate illegal scales, read one selected local factor, reconstruct and challenge
Repro: bash replay.sh
Hardware dependency: none
