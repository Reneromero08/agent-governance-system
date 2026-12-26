# E24 · Predict the measurement before reading it

Research-Gate: diagnostic arithmetic transfer with fixed costs and controls. No tuning or promotion.

[Program](../PROGRAM.md) · [Frozen design](PLAN.md) · [Proof and scope](LAW.md) · [Forecasts](forecasts.json) · [Scores](scores.json) · [Simpler rule](simple.json) · [Replay](replay.sh)

**The Compass predicted which of 96 unseen products would most clearly separate two mixtures with identical wave readings. It picked the strict maximum in both arithmetic families.** One extra reading then sufficed to predict 32 other product coefficients on every mixture in each calibrated simplex. The two packet tests passed 1,152 of 1,152 comparisons.

The strongest negative finding matters just as much. **The sophisticated choice was unnecessary for the stated accuracy.** After grading, the first pair with two visibly active factors also worked. One calibrated prime and the next wave height tied in the planned comparison. The advantage of the chosen product over the first active pair was a larger separation margin. No acquisition advantage has been established.

![Where each product can distinguish the same two worlds](channels.png)

## What transferred

The two panels have different arithmetic. Both expose the same interface of 34 anonymous sources. Every source is itself a distinct positive blend of 34 pure modes. None of the pure responses, mixture weights, prime names, family names or field labels enters the reader. It knows which role each channel can play and relies on the same source order across measurements. The packets are simulated mixtures of independently evaluated infinite functions. The two families share a measurement design.

| | A · class characters | B · quadratic Dirichlet characters |
|---|---:|---:|
| Arithmetic | Discriminant $-3119$, 34 inverse pairs | 34 primitive characters with distinct prime conductors from 5 to 353 |
| Products certified to split, before observation | 36/96 | 96/96 |
| Directly verified splits | 36/96 | 96/96 |
| Chosen product after revealing names | $17977\cdot18097$ | $17981\cdot18061$ |
| Absolute gap between the two rival replies | 0.000627196 | 0.012496948 |
| Future answers blocked by this pair before the added reading | 21/32 | 32/32 |
| Future answers certified after it, across the full allowed simplex | 32/32 | 32/32 |
| Worst certified error, rounded up | $6.29\cdot10^{-9}$ | $7.38\cdot10^{-9}$ |
| Largest observed error bound across 18 packets, rounded up | $1.92\cdot10^{-9}$ | $1.59\cdot10^{-9}$ |

**A concrete example.** The class-character panel has two disjoint mixtures of the calibration sources that give the same 32 recorded scalars at heights 105 through 136. On one future question their true answers differ by about 0.00057249. The allowed error is $2^{-16}$, about 0.00001526. A common answer would need an error of at least half the gap on one mixture. The chosen normalized coefficient at norm 325,329,769 splits the pair by about 0.00062720 against a combined reading uncertainty of $2^{-31}$. The remaining 31 questions were judged separately.

### What the entropy measures

The experimental state is a point of a 33-dimensional simplex. Normalization and 32 independent wave quadratures leave a one-dimensional kernel. The positive and negative parts of a vector along this kernel give a concrete rival pair. The exact kernel of the rounded rows supplies an identical baseline packet within the physical intervals for the two rivals. The corresponding worst-case residual Hartley entropy is one bit. The selected product gives disjoint reply intervals and removes that bit.

As [E23](../faces/REPORT.md) showed, learning a binary answer says little about every other question. In this case a second calculation bounds a family of numerically continuous answers **on all points of the calibrated simplex**, including points outside the packet sample. The observation radius is $2^{-32}$ per queried scalar, with exact normalization. The weight floor from E23 is gone. The question about exactly which modes are present is also gone.

For these 32 future questions together, the minimum number of added scalar readings is **exactly one** at the stated resolution and baseline access. Necessity follows from even one target with disjoint acceptable-answer intervals on the common baseline. Sufficiency follows from the uniform decoder bound. On the class panel the other 11 questions lack this particular lower witness. Eight are identically zero. A failure to rule out a common answer on one pair gives no universal guarantee for the other three.

## Why the observer could predict a channel it had never measured

Multiplying two mixture averages generally gives the wrong answer. Instead learn what multiplication by $x$ does to an entire row of responses. The 34 anonymous sources give a coordinate system. Put the mixed replies at 34 independent auxiliary primes in a matrix $A$, and their replies at products with $x$ in $A_x$. On the supplied multiplicative model,

$$T_x=A^{-1}A_x,\qquad r_{xy}=r_y T_x.$$

The action is unchanged by changing the auxiliary basis. It transforms by conjugation when the source coordinates change. **The reader can apply multiplication without first identifying which mode is which.** The human team supplied the operator construction and the rules of the inventory. The Compass computed the operators, synthesized new rows and selected the measurement. It did not autonomously discover multiplicativity.

The deeper invariant is the restriction of each question to the directions that observations leave open. Here there is one such direction $d$. A new measurement $c$ constrains a future question $f$ in proportion to

$$\frac{f d}{c d}.$$

This ratio survives any invertible change of coordinates that transforms the state and questions together. It controls the contribution of the new channel's error. Other errors still propagate from the old readings. See [the quotient argument and uniform bound](LAW.md).

## Attempts to break the result

| Matched access after 32 baseline scalars | A · certified questions | B · certified questions |
|---|---:|---:|
| Chosen product | 32 | 32 |
| First product | 0 | 32 |
| Weakest predicted product | 0 | 32 |
| Strongest among the 24 individual factors | 32 | 32 |
| Other quadrature at height 105 | 8 | 32 |
| Real part at height 137 | 32 | 32 |
| First pair with two visibly active factors, retrospective | 32 | 32 |

* **Direct verification.** The 256 product rows across both families contain 8,704 scalar comparisons on calibration sources. Every direct measurement agreed with its forecast enclosure. There were 188 nonzero rows. Counting only the 56 nonzero future rows across the families gives 1,008 successful packet predictions. The other 144 come from eight zero rows on A.
* **Broken multiplication.** Multiplying the two marginal means failed on at least one source on every one of the 188 nonzero rows. Independently drawing the latent modes for the two factors failed validation on all 14 active multipliers. So did cyclically shifting the source bindings of the fitted product block while keeping the validation block fixed. The two inactive multipliers on A were unaffected, as expected.
* **Is ranking necessary?** The [retrospective control](simple24.py) used only the single-prime calibration readings to pick a pair. It classified all 192 split decisions correctly by asking whether each factor had any entry excluding zero. Its chosen gap was about 0.00002745 on A and 0.00048951 on B. The Compass increased those margins about 22.8 and 25.5 times. Every answer still passed under both choices. The simpler selector also used the operator forecasts to decode the targets. Its different extra reply was replayed from the direct data with a fixed positive perturbation under the same uniform bound.
* **The instrument matters.** Additional real and imaginary measurements are charged separately. In particular B's other quadrature at 105 sufficed. On a device delivering complex pairs together, the scalar lower bound would not be the price of an extra physical site. A's common phase makes that particular orthogonal component redundant for resolving the pair. Measured gap upper bound there was below $1.02\cdot10^{-20}$.

## Acquisition, independence and costs

[The protocol](PLAN.md) was fingerprinted before acquisition. Its original SHA-256 was `fe56f2bcf798727582c741bbc3d58ab66dc25b45f4f785aee1a0a6909fc2a5fb`. A shared Git lock delayed the commit. The Lab hook required the declaration to begin with `diagnostic`. Removing `one ` before that word and updating the plan reference in [the receipt](audit.json) left every numerical rule and forecast unchanged. The plan, source, calibration and [forecast](forecasts.json) are together in `3b4968bdd`. No candidate or future product measurement was acquired until that commit. The forecast digest before and after the header change was `9223eb8f3512a29c9cf2d4b1d68e712832a34306ffc0191a7b6a8350bf0fb162`.

1. [Acquisition](measure.py) evaluated genuine infinite class $L$-functions on $1/2+it$ using the [E19 Bessel expansion](../critical/source.py), checked 102 values against [split theta sums](../critical/holdout.py) and verified 64 principal counts with CatOS. The quadratic transfer evaluated 34 primitive Dirichlet $L$-functions with FLINT and checked 102 values by finite sums of Hurwitz zeta values. Those latter checks share the same arithmetic library. A has fresh heights on a field used in E23. B is a new family. The 34 mixtures per family are anonymous to the observer and full rank. Their hidden integer weights range from one through seven before normalization.
2. Each panel used 512 prime rows to choose anchors, 24 individual factor rows, 336 auxiliary products and 65 real wave components across 34 calibration sources. That is **31,858 calibrated scalar values per panel** including the control components. The implementation computed both components at 137 and retained only the real one. There were 13,671 distinct Bessel evaluations counted across sites on A and 1,122 character $L$-evaluations on B. Calibration precision was $2^{-68}$. Only the selected 42 auxiliary rows were exported. Sources were mixed before reaching [the observer](reader.py).
3. [Challenge acquisition](challenge24.py) used direct reduced classes at the composite norm via roots of congruences on A, with a lattice check on all 35 folded forms at the first nonzero product. B used Euler's criterion at the composite integer, with 34 character checks at the first product. The independent checks on held-out products do not multiply the forecast rows together. The acquisition script and calibration do share underlying arithmetic functions. The sequestering is reproducible in this repository, with no external custodian.
4. The simulated experiment acquired every candidate and future row on calibration sources for grading, another **4,352 values per panel**. A deployed policy reads 32 scalar quadratures at heights 105 to 136 and one extra coefficient. The replay also acquires comparator replies for the identical packets. [The decoder](predict24.py) uses only the assigned extra reply for each arm. [The audit](audit24.py) scores the two adversarial packets and 16 fresh interior packets per family. A reader allowed to measure 32 targets directly could buy those 32 readings and skip the entire reconstruction. With the original 32 wave readings already available the model uses one incremental query. With a cold start there is no claim of savings.

Six [Lean statements](Product.lean) received [FormalGen verification](kernel.json). They cover abstract inverse and transport identities, a commutation implication, two gap implications and scalar nonvanishing. They do not formalize the analytic expansions or interval matrix solver. Three Sol reviews addressed the observable multiplication law, anonymous calibration leakage and the sign-pattern obstruction. The [graph lead on exact proportionality](../../../../../_lib/likelihood.py) required preserving ratios by exact comparisons. Here the [rounding counterexample](../../../../../_refactor/handoffs/GRAPH-20261226101143.md) informed interval and integer boundaries. The [Compass transfer warning](../../../../../_refactor/handoffs/COMPASS-20261226085557.md) motivated reporting separate control outcomes.

Run `bash replay.sh` here with the Lab environment, Python FLINT, SciPy, Matplotlib and Lean 4.37.1. A full one-thread replay passed in 88.44 seconds with peak resident size 471,364 KiB as measured by GNU time. Timing is descriptive. The QR pivots, numerical proposals and chart bytes may depend on the installed versions.

## Where the program goes next

The original selection test is spent. Multiplicative actions gave a coordinate-independent way to predict unseen products, yet the two factors themselves had already been involved in measurements. No fresh prime generator was predicted solely from a wave. No optimization of this selector is justified.

A more consequential result was the different value of the second quadrature. [E19](../critical/REPORT.md) used coherent phase across separate anonymous columns. E24 hides those columns behind positive mixtures. The next question is whether rotating a whole mixture table by a candidate functional-equation phase exposes a subspace whose dimension counts how many hidden modes share that phase. A one-dimensional subspace might identify the mode and make a genuinely new prime predictable without arithmetic calibration. Repeated phases should warn when that reasoning fails. This is a prospective hypothesis for E25 and the program review.
