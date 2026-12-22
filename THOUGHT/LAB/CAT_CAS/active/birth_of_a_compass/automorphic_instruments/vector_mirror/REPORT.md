# One reflection revealed an arithmetic table

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior

Research-Gate: diagnostic vector transfer, independent summation and a conditional impossibility result. No optimization.

**On two new systems the Compass recovered how all the channels transform together. It then used that transformation to predict a different operation.** The learned reflection matrices yielded all 416 unordered channel products, including repetitions. Three phase probes per system predicted all 32 unmeasured phase translations. The same matrices predicted all 114 withheld complex Dirichlet values.

![Learned channel matrices and phase choices](MIRROR.png)

## Why this changes the next question

The [previous comparison](../anonymous_angles/REPORT.md) supplied a common reflection law and the individual phases lost the common scale. The [anonymous scalar return](../anonymous_return/REPORT.md) could pair channels. Here every reflected coordinate combines every input, with a nonzero coefficient on each. Given only these systems in this basis, a signed channel match fails even if selected after seeing the target.

There are three levels of evidence. The reader inferred the scale, weight and all entries of the mixing operator under a proposed inversion model. It discovered that multiplying two normalized columns always gives the average of two columns. After receiving a quadratic translation hypothesis it used that arithmetic table to choose which channels to measure. Finally the [infinite proof](SOURCE.md) independently explains why these operations are compatible. A finite fit alone cannot establish that identity globally.

For example, in the 13-channel system the first two phase probes both returned zero turns. Their combined phase could still have been either 1 or 4 in fifths of a turn, in the negative-exponent convention. One imaginary sign chose 1. That sign selected between two ways of identifying a sum and a difference. The common source of both ambiguities is the loss of orientation when opposite vectors have one label.

## What the tests actually cost

| Result | First system | Second system |
|---|---:|---:|
| Anonymous channels | 13 | 25 |
| Inferred scale N and weight k | 775, 3 | 2303, 5 |
| Matrix entries checked against the source | 169/169 | 625/625 |
| First sufficient prefix of 12 generated pairs | 5 | 8 |
| Pairs sufficient if told the trace, retrospective | 2 | 5 |
| Period recovered from products | 5 | 7 |
| Unordered products checked | 91/91 | 325/325 |
| Unseen translated components | 10/10 | 22/22 |
| Reflected spatial components | 39/39 | 75/75 |
| Complex continuations | 39/39 | 75/75 |
| Right-hand direct series checks | 13/13 | 25/25 |

The 114 continuation checks cover three vector arguments per system, including one on the critical line. These are coupled coordinates of six predictions. The maximum absolute discrepancy bounds were 9.80·10⁻⁴⁰ spatially, 5.13·10⁻²² in continuation and 1.67·10⁻¹¹ for the separate direct series at the far right. Every reported comparison also required overlapping intervals.

* The scale search consumed one anchor and 2,201 full vectors per system at 10⁻²⁸ per component, 83,676 complex readings in total. Scale candidates were integers 400 through 2600. Every norm comparison permits a free real exponent, but an **integer** exponent alone singles out the same answers as the angle test. No claim of optimal acquisition.
* Each fitting pair contains two full complex vectors at component precision 10⁻⁷⁵. All 12 per system were supplied. The reader stopped using them once the forced eigenspaces spanned the ambient space. The [prefix bounds](LAW.md) count fitting pairs in isolation. The phase tests reuse the original anchor and add three components per system at 10⁻⁴⁸. Additional test inputs were three more spatial vectors per system at 10⁻⁵⁰ and three full complex series vectors per system from numerical integration.
* Identity and even the best individual signed input failed all 114 positions in each of the two reflection tests at 10⁻⁸. Swapping labels 0 and 1 on both sides of the matrix failed 93/114 in each. A wrong cross term changed 24 of the 32 hidden translations and failed all 24 changed positions. The remaining eight could not detect it.
* The [retrospective calculation](BIT.md) used both existing phase replies and one sign from the third. Across 1,248 choices of ordered independent axes and third label, 140 required no extra bit and 1,108 had exactly two alternatives. The lower bound is for querying a quadratic assignment on a fixed table. No additional one-bit instrument was physically run.

[Plan](PLAN.md) · [Operator](mirrors.json) · [Audit](audit.json) · [Direct integral](MELLIN.md) · [Operator proof](LAW.md) · [Arithmetic checks](orbit.json) · [Kernel](kernel.json)

## What survives losing the channel names?

The [Compass handoff](../../../../../_refactor/handoffs/COMPASS-20261222173918.md) asked for different interventions consistent with the same anchors and times. In the [registration test](ANCHOR.md), two recorders share their operator and two named anchor histories. The second record's other histories are withheld. The only allowed freedom is a consistent relabeling preserving the operator.

Exactly two bindings remain for any odd prime in this construction. They agree forever at both anchors and exchange the proposed sum and difference. The first system must choose between slots 6 and 7 and the second between 15 and 16, using zero-based indices. The candidate slots separated at every one of the 2,202 pilot heights in both systems, and at all six continued arguments. The smallest continued gap exceeded 0.113. [Results](anchors.json). This changes which channel to ask for, even when no further observation of either anchor can help. This is a separate counterfactual on the same functions. It makes no claim about an adapter or actual new spectra.

## Limits and reproduction

The author chose the sources and anticipated the symmetries. The input-restricted programs saw no roster or Fourier template during matrix inference. The model supplied homogeneous reciprocal inversion, a real orthogonal involution and integer scale window. The observer also received the orientation of the complex height coordinate, integral weight for continuation, the normalized exponential Mellin kernel, a two-column product test and later the quadratic translation grammar. The angular variables, discriminants, modulus, power and specific operator were hidden. Dimension itself reveals the modulus if the observer already knows the source family. The table period is a consistency check against that shortcut.

These are genuine infinite partial theta series on nonprincipal ideal lattices of discriminants −31 and −47. Each component is an arithmetic Dirichlet series. The test does not establish an individual Euler product for each channel. No archived 76-level data, synthetic gain models, new Picard bands, neural training or physical measurements enter this study.

Run **bash replay.sh** here with the Lab environment, python-flint 0.9, Pillow, DejaVu Sans and the repository FormalGen/Lean installation. The manifests bind local files, without external timestamps. Reading guards are checks on ordinary program data flow. The original scale reader hit an interval power issue near zero. Explicit multiplication fixed it. Propagated complex power radii also exceeded the requested precision. Restarting the exponential every 32 powers fixed the enclosure and replayed the identical original pilot. The original manifest digests remain here. [Lean](Mirror.lean) verifies three supporting algebraic identities with a statement lock. Separate numerical tests and arguments cover everything else. OpenCode review was unavailable because managed Scratch could not attribute the active turn.

**Next question.** The gas comparison so far checks a Dirichlet sum. Can an observer derive which linear combinations of the recovered channels carry multiplicative prime laws, then predict a withheld prime action that moves between ideal classes? A class transition changes the accessible wave space. Requiring a prediction there would expose a failure that another precision sweep inside one lattice could never see.

Carrier: software_orbit
Geometry: reflection of partial theta waves and arithmetic of channel products
Tape-native loop: find a scale, infer a mixing law, predict hidden transforms, audit against the lattice
Repro: bash replay.sh
Hardware dependency: none
