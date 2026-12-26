# When the only answer left is wrong

**Knowability Engine E9 · Primon · 26 December 2026 UTC**

Research-Gate: diagnostic mathematical result and counterexamples. No optimization, deployment or priority claim.

[Proof and impossibility boundary](LAW.md) · [Frozen questions](PLAN.md) · [Forecast](forecast.json) · [Arithmetic readings](signals.json) · [Transfer plan](TRANSFER.md) · [Exact graph examples](spin.json) · [FormalGen receipt](kernel.json) · [Replay](replay.sh)

A positive mixture of three genuine infinite series, none from the proposed field, can pass both local prime probes, two ordinary readings and one reflection of a pure wave. **A second well-chosen reflection rules out every positive mixture containing a different discriminant**, even when the missing fields have no prescribed upper bound. This is exact in the stated analytic model. A finite instrument can report how much foreign material might remain.

![Two imitations of the field of discriminant minus 227. Each hits one reflection and misses the other.](reflection.png)

## The example to remember

Ask whether all the signal comes from discriminant −227. Take a nontrivial class character whose value on a prime above 11 is $\exp(2\pi i/5)$. At 11 the response is approximately 0.618034. At 19 it is −1.618034. Together they specify a pure mode even against all positive mixtures **inside this field** by [E8](../expose/LAW.md).

The Engine found the same two class actions in −79, −127 and −523. The local ratios agree at **every** real temperature greater than one. Even exact local answers can leave the wrong field as the unique answer inside the catalogue.

The observer chose ordinary points 9.5 and 12.5. Reflection across the central line sends them to −8.5 and −11.5. Compare each reflected value, after the known gamma and target scale correction, with its ordinary partner. A ratio of 1 means agreement.

| Source | Amplitudes on −79, −127, −523 | First ratio | Second ratio |
|---|---|---:|---:|
| Pure −227 | None | 1 | 1 |
| Rival A | 0.70707040, 0.29238836, 0.00054575 | 1 | 12.210 |
| Rival B | 0.70743337, 0.29252645, 0.00004469 | 0.08341 | 1 |

Both rivals also match the absolute ordinary values 0.999954453647… and 0.999998272011…. Each row uses one fixed set of amplitudes throughout. The rounded amplitudes in this table illustrate the construction. The exact choices solve three linear equations. Arb balls exclude a zero determinant and certify all three weights strictly positive. Only those three coordinates enter the solve. The remaining reflection is then scored. The source computes all coordinates in one process, so this is a mathematical holdout with inspectable dependencies, without process isolation.

## Why there is a guarantee

A field smaller than the target contributes a negative error in each reflection. A larger field contributes a positive error. The two can erase each other once. The observer finds a pair of points where the ratio of the second error to the first is strictly larger for **every** larger field than for **any** smaller one. Subtract a suitable multiple of the first error from the second. Now each foreign field contributes with the same sign. The detector needs neither its identity nor its weight.

The useful invariant is the ordering of those ratios. The unknown character changes with the temperature. We bounded that change uniformly from the arithmetic instead of treating the two readings as moments with identical weights. [The proof](LAW.md) gives a margin per unit of original foreign amplitude and a counterexample for every deletion of one of the four measurements under the positive-mixture promise. The latter statement applies to these four coordinates. It does not price arbitrary new measurements.

A further deduction removes the supplied target. In exact arithmetic a first reflected pair proposes a discriminant, or immediately rules out a single field. A second, adaptively chosen pair can test the proposal. The elementary bound can require a very distant point. This deduction was made after the frozen runs and has no experimental speed claim.

## Forecast and checks

The structural search found 149, 85, 2 and 0 admissible tuples at class numbers 5, 7, 11 and 13 respectively. Each retained representative was the first in the declared ordering. The cases were deliberately selected for common local actions and opposite signs at 2. The zero at 13 concerns the [bounded search](design.py) only. The arithmetic plan and rational forecasts were committed at `977b48661` before evaluating E9 signals. The spin plan and unchanged detector were committed at `15fd9e6e1` before graph scoring.

| Target | Donor magnitudes | Local primes | Chosen m, n | Doubling m, n | Held-out difference A / B | Foreign mass ceiling at zero score |
|---:|---|---|---|---|---|---:|
| 227 | 79, 127, 523 | 11, 19 | 9, 12 | 8, 16 | +11.20992 / −0.91659 | 1.61 × 10⁻¹⁰ |
| 827 | 151, 223, 2083 | 31, 19 | 11, 14 | 9, 18 | +14.97897 / −0.93741 | 1.01 × 10⁻⁹ |
| 2027 | 271, 1303, 2731 | 41, 359 | 12, 15 | 10, 20 | +1.44156 / −0.58940 | 1.30 × 10⁻⁸ |

The differences are corrected reflected minus ordinary values. The ceilings are rounded up in original amplitude units for a measured zero, conditional on the stated error model. The search minimized the highest index, then the lower one. The narrower range sometimes sacrifices margin, particularly at 227. Doubling is a valid simple proof strategy.

* **Independent evaluations.** The [source](source.py) uses 288-bit Arb arithmetic, a right series through 8,192 and a spatial heat sum through 1,024 with explicit infinite remainders. The largest enclosed absolute difference after conversion back to ordinary units was below $5.78\times10^{-29}$ across 30 comparisons. Both implementations use the same class assignments. The index-line test checks the prime actions independently of the scout.
* **Controls.** All nine pure foreign donors were rejected. Nine target-only cases covering the original character, an alternate character and their mixture remained unresolved. All three tiny additions of weight $2^{-96}$ gave the same four words as the original. Three signed combinations canceled both defects. The guarantee requires positivity.
* **Acquisition.** The detector consumes four scalar readings with 48 fractional bits after correction. The largest stored magnitude took 67 bits including fractional bits, before a sign bit. Raw negative-side values reached $1.42\times10^{50}$. The two illustrative local readings are extra. At 827 and 2027 both local children round to the parent at this resolution. Their exact identities follow from the class actions, not from resolving those rounded differences.
* **Limits on independence.** The source knows every component to generate the challenge. The [reader](observer.py) receives only the four corrected words and public rational forecast. A real observer needs independent access to the continued values. Generating them by imposing the proposed target's functional equation on right-side readings would force a false pass. Here the spatial generator uses the true individual lattices. We have no black-box continuation method from a finite gas trace.
* **CatOS.** Inverting the CatOS rectangular log-derivative agreed with direct odd counts through 511 on all 12 fields. The rectangular and principal odd data already differ on four. The discrepancies for 2083 and 2731 lie beyond the window and escape it. This checks the available arithmetic interface. CatOS did not supply reflected readings.

## Transfer to spins with no change to the reader

In a ferromagnetic graph, flipping every spin leaves each edge disagreement unchanged. It changes a subset of size k into one of size d−k. The same two-error test now asks whether every graph in an unknown positive mixture has the proposed number of vertices. Complement symmetry replaces analytic reflection. A binomial bound replaces the arithmetic bound. [Derivation and sealed test](TRANSFER.md).

We enumerated 74,752 configurations and cross-checked cycles and paths with transfer matrices. Each cell below attempts 1,584 donor triples. Counts are successes with strictly positive weights from nonsingular exact solves. Overlapping trials share graphs.

| Target cycle | First reflection matched | Second reflection matched | Detected using both |
|---:|---:|---:|---:|
| 5 sites | 450 | 432 | 882 / 882 |
| 8 sites | 456 | 420 | 876 / 876 |
| 11 sites | 456 | 420 | 876 / 876 |

The same-size path and cycle controls passed in all three sizes. The [exact replay](spin.py) checks the support margin and all held-out discrepancies. This is reuse of the decision procedure across two physical laws. I supplied both physical transforms. The Engine chose its arithmetic measurements within a supplied search space.

## What a simpler observer can do

**On the six challenges, try prime 2 first.** The normalized coefficient at 2 exposed all six arithmetic imitations. Its analogue, the linear coefficient divided by the first reading, exposed all 2,634 graph imitations. Those checks compare with the specific target, and require coefficient access. The graph coefficient can also change within a fixed size. For the arithmetic case, the single donor at the larger discriminant in each row has the same zero coefficient at 2 as the target. The coefficient is a useful challenge but cannot certify coverage. Checking both individual discrepancies also tied the combined detector and is sufficient for rejection. Combining them supplies the uniform proof and the mass bound.

The new inference is a way to test a modelling assumption without enumerating all rivals. A separate problem is to identify or reconstruct what was omitted. The next high-value test is whether the same distinction can be made with **affordable observations near the central line**, where one cannot rely on massive amplification at negative real arguments. Keep physical access, precision and amplitude costs explicit.

## Evidence and credit

The [Compass observation about a missing truth](../../../../../_refactor/handoffs/COMPASS-20261226042006.md) and [earlier pure-level work](../../automorphic_instruments/outside_inventory/REPORT.md) motivated this question. Sol reviewers challenged the sign, three-coordinate lower bound and spin transfer. The parent derived the detector, implemented the source and tested it. [Seven locked statements](Mirror.lean) passed FormalGen, including a check that a statement mutation breaks the lock. The real and analytic parts remain mathematical arguments outside Lean.

Numerical functional-equation checks and conductor searches are established techniques, including [PARI/GP's conductor search](https://pari.math.u-bordeaux.fr/pub/pari/manuals/2.11.1/users.pdf#page=476). This report concerns a specific support theorem for positive mixtures. Publication novelty and independent external replication are open.

Run `bash replay.sh` here. The full replay took about 19 seconds on this shared host, using one thread per stage. It uses the Lab Python 3.14 environment, python-flint 0.9.0, CatOS, FormalGen, Lean 4.37.1 and system Python with Matplotlib for the figure. The launcher accepts `MIRROR_PYTHON` and otherwise uses the existing local wheel if the Lab Python lacks flint. No installation or GPU changes.
