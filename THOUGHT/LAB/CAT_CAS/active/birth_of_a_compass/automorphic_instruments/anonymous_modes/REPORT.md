# A missing wave and a missing prime are different problems

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access

Research-Gate: diagnostic one fixed transfer and a constructive obstruction. No optimization or deployment claim.

**The Compass could reconstruct every missing row of a partially observed prime column. The other 45 primes together could never force the first observation at that prime in this family.** Both statements hold in the same genuine modular systems. The resource that changes the answer is the shared relation between waves at a single prime.

![A genuine alternative changes the fourth reading](MODES.png)

## The decisive example

Take the 27 twists arranged on three ternary axes. The Compass saw tied rankings at 14 anonymous primes and inferred how to add row labels with row 0 as origin. It chose rows 0, 1, 2 and 3 for each new prime. At prime 149 two complete families give the same values on rows 0, 1 and 2. They even agree on all rows at the other 45 primes of the experiment. On row 3 they give **+0.024865** and **+1.064933**. The fourth measurement settles the column. It predicts the remaining 23 entries.

There are 81 possible affine changes of the column within this explicit orbit. Four independent readings reduce the count to 27, 9, 3 and 1. The [proof and construction](LAW.md) explain why any strategy needs at least four here and how an observer can attain four. The experiment used **128** readings to recover **864** entries on this bank over 32 target primes. For comparison the cyclic family of the same size used **96**. The difference comes from the number of independent directions and the projection onto the real axis.

## What was learned

Each column is a real projection of a character of an unknown finite abelian group, with a generic phase or a constant reading. The reader is given that model, an odd order promise and stable links between rows. It is given the descending rank with ties of each calibration column. It receives no arithmetic formulas, group, dimensions, conductor, amplitudes, prime labels or axes. Unfolding each order around a circle gives a candidate addition table. Closure, separation and future answers test it. The [earlier decoder](../prime_return/REPORT.md) needed the quadratic ideal model.

| Source | Calibration readings | Target readings | Unpurchased correct | Constant fill correct |
|---|---:|---:|---:|---:|
| Seven fresh Δ twist families | 2,086 | 725 | 4,043 / 4,043 | 639 |
| Nine earlier Hecke families | 1,274 | 694 | 2,218 / 2,218 | 1,430 |

On the new systems, 608 readings came from the origin and shortest generators. Another 117 were chosen to discriminate between competing real sinusoid fits. The other 107 target columns required no extra reading. The [608 prefix witnesses](rivals.json) are modular twists. The extra 117 decisions distinguish fits in a broader real model. We have no proof that all those extra readings were arithmetically necessary. Of the 4,043 entries, 3,935 were on nonconstant columns. Worst absolute error bound below 1.66·10⁻¹³, with 10⁻⁸ required. These coupled values count entries, not independent discoveries.

**Disjoint observers.** In a retrospective audit, an observer holding only rankings at the 32 target primes recovered the same addition table as the one holding the other 14 primes in every bank. Both used the same row binding and origin. Independent controls compared the table with the actual twist coordinates or the older angular extension ratios. Permuting rows independently by column broke recovery in 15 of 16 banks. At size three every ordering is affine, so that control cannot work. Plain rank without unfolding worked on the four exponent-three systems only. File order gave a shortest spanning prefix on six new systems and eight older ones. Geometry mattered even though this particular ordering often got lucky.

## A single sign links real measurements to complex L-values

After the real experiment, we disclosed prime labels, actual real calibration values and the local determinant rule for a unitary twist of a real level-one eigenform. The Compass chose 17 or 29 as a reference in each new bank. At row zero, **45 real product coefficients and one sign per bank** suffice to orient the other 45 prime phases relative to that reference. Conjugating all coefficients leaves every real measurement unchanged. Both orientations are genuine modular possibilities when the orientation convention is withheld.

* All 6,854 complex coefficients passed against independent character calculations. The 153,900 unpurchased pair products were algebraic consistency checks.
* All 149 normalized L-values at **5 + 1.25i** passed against an independent ordinary Dirichlet series. The worst interval difference was below 7.75·10⁻⁹ including both infinite tails. Reversing the sign failed all 149 checks, with smallest separation above 0.000553.
* The combined experiment charges 2,086 real calibration entries, 725 target entries, 315 products and seven sign bits, plus prime labels in the second stage. Calibration numbers were retained for this release. Full data generation and independent verification use the whole table. This measures access by a restricted reader. It gives no end-to-end time saving.

## What remains invisible

The auxiliary characters change an arbitrary prime direction independently on this finite panel. All characters within each bank have the same conductor, deliberately enormous at 324–329 digits. They can have different central characters. If we remove the shared relation between rows, a genuine new twist can even change one unpurchased cell while leaving every other cell of this panel fixed. Calibration alone cannot guarantee that the law continues. The frozen reader can therefore be right throughout these cases while remaining unable to certify its own premise.

The next global question is **which independent restriction actually forces the missing prime?** Use a low, fixed level with specified central character, a complete independently checked space and a prime omitted together with its multiples. Compare the dimension of the surviving Hecke eigenspaces before any held-out value is read. If a multiplicity survives, exhibit a pair of genuine forms and seek a new measurement. Varying more ranks on these seven families cannot answer that. No new Picard existence or critical-line claim follows here.

## Audit trail

[Design](PLAN.md) · [Reader](reader.py) · [Score](score.json) · [Constructive proof](LAW.md) · [Complex extension](PHASE.md) · [Validation](validation.json) · [FormalGen receipt](kernel.json)

Run **bash replay.sh** in this folder with the Lab Python environment including python-flint, Pillow, Lean and FormalGen. Reader and forecast manifests precede scoring. The process-local file guard checks ordinary file opens after imports. It provides an audit convention, with no adversarial sandbox or independent timestamp. The designer chose the sources. Earlier systems are retrospective.

The [initial verifier](grade_initial.py) stopped on a secondary diagnostic. It required an entire propagated interval within one rounding unit of the measured center. In 178 cases the unique overlapping candidate had a wider enclosure. The [corrected check](grade.py) asks whether exactly one interval overlaps the rounding cell. The original hash is replayed under the archived filename. Forecasts, target purchases and the 10⁻⁸ criterion remained fixed. FormalGen and Lean checked three algebraic identities only. External OpenCode review was unavailable because managed Scratch could not identify an active turn for allocation.

Carrier: software_orbit
Geometry: cyclic orders, affine generation and independently variable local directions
Tape-native loop: unfold ranks, infer addition, request rows, predict missing entries, challenge with twists
Repro: bash replay.sh
Hardware dependency: none
