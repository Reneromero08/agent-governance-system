# The reflection law can be visible while the eigenform stays hidden

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports

Research-Gate: diagnostic finite-family theorem with a separate counterexample. No training, optimization or new Picard sweep.

**The Compass recovered the reflection parameters on all 42 anonymous waves.** Every retained rule correctly predicted the relation between values at three withheld complex coordinates per wave. Then two other genuine eigenforms gave exactly the same rounded seven-reading record as one another. Their prime-2 coefficients have opposite signs.

![Measured phases on the 42 waves and the separate dimension-two obstruction](CUSPS.png)

This moves from the [Gaussian Picard pair](../picard_contour/CONTOUR.md) to holomorphic forms on the upper half-plane. The observer was blind to the family and identities. The designer knew the family. The instrument measured actual mathematical functions with interval arithmetic. No independently acquired physical signals, historical levels, learned weights or synthetic nuisance channels enter the score.

## What went in and came out

| Available record | Consequence on this family |
|---|---|
| Three log amplitudes near infinity | All 42 records agree after quantization. |
| Add three at the other cusp | 30 classes. Weight and reflection scale identified. 18 singletons, 12 conjugate pairs. |
| Add the sign of the imaginary part at the selected site | 42 classes, checked retrospectively. One extra bit is necessary in the worst case and sufficient **given this finite family**. |
| Actual trial gives both coordinates of unit phase | 24 require the conjugate rule. Both rules survive on the other 18. Numerical phase predicts the complex multiplier. |
| Three withheld points per wave | 126/126 dual predictions passed. 72/72 excluded direct predictions failed. All 54 retained direct predictions passed. Flipping the phase sign failed on all 126. |

The one-bit result identifies a member given a catalogue. It cannot reconstruct a general complex multiplier to high accuracy. For a pair related by complex conjugation of the Fourier coefficients, **any** sequence of brightness readings on the imaginary axis is identical, even adaptive, continuous or noiseless. On this panel their phases have opposite nonzero imaginary parts. An off-axis measurement could change the ambiguity.

The [plan](PLAN.md) and [observer](observer.py) hashes are pinned in [the runner](run.py). The observer runs separately for each wave with isolated Python, no site packages or inherited environment, and an audit hook rejecting file opens, imports and subprocesses after initialization. The wire carries a scale X, six signed integer log readings and then two integer coordinates of one phase. It never carries a case number, weight, character or transformed target. The [transcripts](predictions.json) were written before [grading](grade.py), which checks their digest. These are reproducibility checks within one worktree. No claim of independent preregistration or hostile-process isolation.

The analyst supplied normalization at infinity, two exponential cusps, the integer weight and scale hypothesis, and the alternatives of direct and conjugate reciprocal transport. The observer inferred the parameters, requested a phase, applied the involution test and retained every surviving alternative. All 42 requests used i/4096. **A fixed seventh reading ties the active rule.** The wire precision is demanding. Log amplitude means log |F|, half log intensity. The largest negative log magnitude exceeds 102,000 in absolute value. Access to 10⁻¹⁴ log and phase ticks there is a strong instrument assumption.

## The invariant and its arithmetic verification

Take Δ times 1, E₄, E₆, E₄², E₄E₆ or E₄²E₆. These span the respective one-dimensional cusp spaces of weights 12, 16, 18, 20, 22 and 26, by the level-one ring and dimension formula. Normalizing the first Fourier coefficient to one makes each a Hecke eigenform. See [MIT on cusp forms and Hecke operators](https://math.mit.edu/classes/18.783/2023/LectureNotes24.pdf) and [normalized eigenforms](https://math.mit.edu/classes/18.786/2024/LectureNotes15.pdf). Use the trivial character, the quadratic characters mod 3 and 7, and both quartic characters mod 5 and 13. Write q for the character modulus, including 1. For each primitive χ let

    Fχ(z) = Σ aₙ χ(n) exp(2πinz),   Fχ*(z) = conj(Fχ(−conj z)) = F_conj(χ)(z).

[The source](source.py) evaluates the base form with the lattice invariants and modular discriminant. It sums translates f(z+a/q) weighted by conj(χ(a)) and divides by the Gauss sum τ(conj χ). The Fourier series above follows by summing each exponential. The wave source uses a library that performs modular reduction. Keeping the twist law out of the observer does not remove that mathematical input from the experiment.

Here is an independent derivation of the target. For a unit a choose d with ad=1 mod q and b=(ad−1)/q. The determinant-one matrix with rows (a,b),(q,d) takes z−d/q to a/q−1/(q²z). Apply the weight-k transformation and reindex by u=−d mod q. The character factor becomes χ(−1)χ(u). The ratio of Gauss sums then gives

    Fχ(−1/(Nz)) = ε (−i√N z)^k Fχ*(z),
    N=q²,    ε=i^k τ(χ)²/q,    |ε|=1.

For q=1 use level-one inversion directly. Applying the map twice cancels the two weight factors. A direct rule requires ε²=1. A conjugate rule requires |ε|²=1. For nonreal ε, this excludes the direct rule before any interior measurement. When the Fourier coefficients are real the two functions coincide everywhere, so no further values of these same functions can distinguish the descriptions.

Taking the Mellin transform gives an infinite consequence. With Lχ(s)=Σ aₙχ(n)n⁻ˢ,

    Λχ(s) = (q/(2π))^s Γ(s)Lχ(s) = ε Λ_conj(χ)(k−s).

Indeed, integrate Fχ(iy)yˢ dy/y, then replace y by 1/(q²y). Both cusps decay exponentially, giving an entire completion. See [the Mellin and Fricke correspondence](https://math.mit.edu/classes/18.786/2024/LectureNotes14.pdf). This identity follows from the supplied modular structure and the translation argument. Finitely many observations alone cannot prove it. The Euler denominator at a prime p is 1−aₚχ(p)p⁻ˢ+χ(p)²p^(k−1−2s) by the level-one Hecke recurrence. It is 1 at primes dividing q. The observer was given neither these factors nor the individual coefficients.

### How six numbers predict the scale

At X, 2X and 4X, fit the shape A + b log X − cX to each log magnitude. For three consecutive values L₁,L₂,L₄,

    cX = 2L₂ − L₁ − L₄,    b = (L₂ − L₁ + cX)/log 2.

At infinity the leading term gives (b,c)=(0,2π). At i/X the reflection law gives (k,2π/N) and leading phase ε. The ratio of decay rates cancels the Fourier scale. The difference of the exponents gives the weight. The observer rounds those two quantities and checks that the inferred integers are close. This eliminates the unknown amplitudes without fitting a form table.

For a uniform error estimate, boundedness of y^(k/2)|f(z)| on a fundamental domain gives |aₙ| = O(n^(k/2)) by Fourier projection at y=1/n. The prime-power generating function has denominator 1−aₚt+p^(k−1)t² with numerator 1. Its radius implies that both characteristic roots are bounded by p^(k/2). Thus |aₙ| ≤ d(n)n^(k/2) ≤ n¹⁴ by multiplicativity and the elementary divisor count. Twisting preserves this bound. On removing the leading exponential the remainder is bounded by

    2¹⁴ r / (1−(3/2)¹⁴ r) < 10⁻⁶⁰,    r=exp(−2π·4096/169).

This bounds both log and unit-phase errors by 10⁻⁵⁹. Allowing one tick per log, the drop error is at most 4 ticks and the exponent error at most 6 ticks divided by log 2 per fit. The smaller drop exceeds 150. Even at N=169 the ratio error is below 10⁻¹². Integer rounding is unambiguous throughout this family.

### Held-out checks

The grader builds E₄,E₆ from exact divisor sums and Δ=(E₄³−E₆²)/1728. It constructs characters independently by power residues. It evaluates the original, dual source and image at each prescribed test location by Fourier series through 1024. For t=|exp(2πiz)| the absolute tail is at most

    1025¹⁴ t^1025 / (1−t(1026/1025)¹⁴).

All 378 evaluations overlap the translated wave enclosures with relative discrepancy below 10⁻²³. The largest certified relative residual for the dual prediction is at most 4.7·10⁻¹⁵. Every excluded direct residual exceeds 0.158. [Results](results.json) store an upper bound for the dual and a lower bound for the direct error in 10⁻¹⁶ units. Direct success when retained and wrong-sign failure are checked separately in code. These are predictions of relations between unseen points, not absolute values from seven readings.

## The counterexample that changes the next experiment

The [additional test](FALSIFIER.md) deliberately breaks the one-dimensional base assumption after scoring. In weight 24 take A=ΔE₄³, B=Δ². Their first two coefficients give coordinates on the full level-one cusp space. Using the first four in the Hecke formula gives T₂ characteristic polynomial X²−1080X−20468736. The distinct eigenvalues are 540 ± 12√144169. Commutativity gives two normalized simultaneous eigenforms. This classical pair also appears in [Ribet’s calculation](https://math.berkeley.edu/~ribet/Articles/invent_28.pdf#page=29).

[The checker](obstruction.py) puts both eigenforms inside the very same rounding cells at all six sites and proves the same positive unit phase. Their common observation returns k=24, N=1, ε=1. They share the full reflection law. The distinct second coefficients cannot be read from it.

One extra binary reply is necessary and sufficient for this pair. With t=exp(−8π), either of

    sign((F(4i)−t)/t²),       sign(2⁶⁴ (L(64)−1))

equals sign(a₂). The first tail is at most 3¹⁴t/(1−(4/3)¹⁴t). The second is at most 2⁶⁴·3⁻⁵⁰(1+3/49) by integral comparison. Both are below 0.0001 against a gap from zero above 4,000. The unscaled residuals exceed 10⁻¹⁹ and 10⁻¹⁶ respectively. A single output bit can require a precise instrument. These are analyst-derived challenges, separate from the blind score. [Exact record](obstruction.json).

This realizes the [Compass board question about interchangeable experiments](../../../../../_refactor/handoffs/COMPASS-20261222074930.md) on an arithmetic pair. The two tests return the same distinction despite using different representations. Their cost and behavior on a wider family may differ. The next blind test should give the observer unresolved arithmetic alternatives and require it to derive a distinguishing measurement and precision budget before accessing the response. Making the seventh phase more accurate cannot separate the weight-24 pair at that site.

## Replay

Use Python with python-flint 0.9.0 and Pillow 13.0.0 with DejaVu Sans. In this directory run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in run grade obstruction plot
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

The first three replays took 1.97, 0.68 and 0.46 seconds respectively with peak reported memory 34,696 KiB. Plot replay also passed. Source, grading and proof share the form choices and arithmetic library. This is a written argument plus executable checks, without a proof assistant or external review. OpenCode could not obtain managed Scratch for this automatic turn.

Carrier: software_orbit
Geometry: cusp decay rates, phase and arithmetic multiplicity
Tape-native loop: infer a transformation and challenge it with disjoint spatial data
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
Hardware dependency: none
