# Two prime masks can locate a common L-value

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies

Research-Gate: diagnostic theorem transfer on one frozen panel. No tuning, policy promotion or new spectral search.

## What the Compass learned

The [plan](PLAN.md) asked for two observables. It also required a pair of feasible waves with conflicting predictions before the reader could spend another observation. The [auditor](check.py) verified **112/112** predictions for both targets and **68/68** such requests. The clearest obstruction came from 20 waves that each had a rival with exactly the same observations. The rivals disagreed on both targets. All 20 pairs separated when the Compass changed one prime at the original height.

![Exact agreement followed by a change of sign at 7](SWITCH.png)

The shared height does two different jobs. Within a known arithmetic family it can repeat an amplitude we already have. Across families it lets us cancel the unknown wave and test the arithmetic. The second use leads to a way to infer local coefficients without specifying the candidate eigenforms.

## A deduction after scoring

Write Hₚ for the complex value after removing all multiples of p. Assume both masks act on the **same** full function at s, each at an unramified prime outside the dilation scale, with real trace aₚ and determinant one. At a nonzero L(s) set

    uₚ = p^(−s)        Wₚ = Hₚ/uₚ        Vₚ = uₚ + 1/uₚ        Z = 1/L(s).
    Hₚ = L(s)(1 − aₚ uₚ + uₚ²)         Wₚ Z = Vₚ − aₚ.

Since aₚ is real, each reading draws a **line in the complex plane of Z**.

    Im(Wₚ) Re(Z) + Re(Wₚ) Im(Z) = Im(Vₚ).

Two nonparallel lines determine Z. Then aₚ = Re(Vₚ − Wₚ Z). A third line must pass through their intersection. At another height the intersection can move, but the trace for the same prime must stay fixed. These are falsifiers of common origin. Passing them alone cannot establish automorphy. This argument uses no gamma factor, completed phase, reflection sign, weight, twist list or eigenbasis. It also applies off the critical line wherever the identities hold. With one line there is generically a continuum of choices if the real traces are otherwise unrestricted. At real s with real observations all rows are parallel. At zeros Z is undefined. For arbitrary complex traces the real constraint disappears.

[Retrospective replay](planes.py) used the recovered scale to select clean masks, then took only the two complex ticks at s=0.5+0.4i per pair. It enclosed the unmasked value and both traces in **280/280 pairs on 104 rows**. Of these, 88 rows had three clean masks and 16 had two. The eight scale-221 rows had only one, as 221=13×17. The smallest absolute determinant exceeded 0.00177. The widest reported diameters were below 2.38·10⁻¹⁵ for L and 4.84·10⁻¹⁴ for a trace. [Details](planes.json). These pairs reuse observations. This tells us how to reconstruct at the sampled height, not how to continue an unknown function to the off-line target.

## What was frozen

The [three-mask theorem](../blind_reflection/LAW.md) concerns identifying a reflection law among 6,144 possibilities. The previous [precision failures](../blind_reflection/REPORT.md) motivate a separate question about the target. We changed both panel and method and cannot attribute a before/after effect to either.

* [Emitter](oracle.py) built 112 related holomorphic cusp waves from four new normalized level-one eigenlines, two each in weights 32 and 34. Eight scales, both copy signs and real primitive characters of moduli 1, 3 and 4 where allowed. No Picard levels or synthetic gain experiments. The author knew the design.
* [Clock](clock.py) received masked critical-line values, the prime and height convention, a scalar completion template, even weights 12 through 34 and D ≤ 512. It tested 17 and 13 then selected the first of 3, 5, 7, 11 dividing no surviving D. A mask is three readings at t=0.4+j·2π/log p for j=0,1,2. A clean mask repeats its Euler factor. Consecutive completed phase ratios test the same D twice. Divisors of D are excused.
* After the law stage the [reader](predict.py) received a model class. One normalized eigenline twisted by χ of modulus q, multiplied by Σ cₕ h^(1/2−s) over divisors of M=D/q² with c₁=1 and c_{M/h}=σcₕ for σ=±1. No other bound on real cₕ. The full reflection sign is (−1)^(k/2)χ(−1)σ. The program had no key, true line, scale list of the panel, actual source coefficient recipe, full value or spatial wave as input.
* It retained compatible models, rotating clean data onto the expected real line. At a fixed height each clean mask gives the same real coordinate after division by its masked base and copy phase. A second reading there can reject a model. For a full column rank system A, with T the transposed midpoint, use B=(TA)⁻¹T if certified. Apply the target row to B before multiplying by uncertain data. Every true solution survives this outer bound. Check all available raw disks, including exceptional masks, against enclosures when available. A loose bound or a missing inverse can cause abstention.
* Both target boxes had to have Euclidean diameter below 10⁻⁷ across all survivors. For extra readings the program proposed concrete real coefficients, using a null direction when possible. It required two waves within every earlier disk of radius 10⁻¹⁸ that differed by more than 2·10⁻⁷ on at least one target. It searched unused clean primes then extra heights and required predicted separation above twice the reading radius. Four extra readings maximum.

## Score and cost

| Paid readings per row | Rows | Total |
|---|---:|---:|
| 9 | 76 | 684 |
| 10 | 12 | 120 |
| 11 | 16 | 176 |
| 12 | 8 | 96 |
| Total | 112 | 1,076 |

Among 68 extra readings, 48 changed height within one proposed family and 20 changed prime across families. The worst witness discrepancy against any earlier reading was below 9.44·10⁻²³. Every challenged pair differed by over 0.0145 on at least one target and by over 7.70·10⁻⁸ on its selected reading. The true discrete model survived every round and was the sole final model in each row. Reversing the reflection sign failed on all 112. [Recorded decisions](final.json) and [audit](grade.json).

| Check | Adaptive opening | Fixed 17,13,3 |
|---|---:|---:|
| Weight and scale after nine observations | 112 | 112 |
| Both targets certified immediately | 76 | 64 |
| Certified request for more information | 36 | 0 |
| Neither a certificate nor a request | 0 | 48 |

The fixed control used 336 separately generated readings after sealing the answers, sharing the first six per row. Its 48 abstentions are a failure of this reader to produce a decision. They are **not** 48 impossibility results. The fixed design tied on law identification. No optimized fixed schedule or equal-cost final accuracy comparison was attempted.

Final worst box diameters were 2.24·10⁻¹⁴ or less for L(0.37+1.91i) and 2.64·10⁻¹¹ or less for y^(k/2)F(z) at z=(0.19+i)/√D, y=Im z. Each box contained the independently computed value. This assumes access to extremely precise masked critical readings. Counts omit the cost of producing them.

## Why the 20 ambiguities are exact

For D=144, 288 and 432 the reader opened at 17, 13 and 5. All three primes are 1 modulo 4. The trivial character and χ₄ give identical local factors on the same underlying eigenline. Reverse the copy sign when moving from χ₄ to the trivial character. This compensates for χ₄(−1)=−1, so both full functions have identical completed phase lines. Hence the exact complex data reduce to one real number per distinct height. At a repeated height the same local ratios hold in both families.

On the untwisted side, remove the fixed endpoints. Each remaining reflected divisor pair contributes one real degree of freedom, and a square center contributes one for positive sign only. For the 20 observed cross-family challenges the dimensions match the number of distinct heights before asking for 7.

| D | Cases | Untwisted coordinates | Extra heights before 7 |
|---|---:|---:|---|
| 144 | 4 | 7 | none |
| 288 | 8 | 8 | 0.85 |
| 432 | 8 | 9 | 0.85 and 1.4 |

[Interpolation](interpolate.py) checked that every rotating divisor and every square real design determinant excluded zero with ball arithmetic. Thus inversion supplies an exact real interpolant to the exact twisted data, even without rounding. Existence follows from the common phase, repeated ratios and invertibility. A residual smaller than 10⁻²⁸ is only a check. These interpolants can be extreme. Their largest absolute coordinate per row ranged from about 720 to 47.5 million. A prior bound or newform restriction could remove this ambiguity.

At the shared height let Pₚ=1−aₚuₚ+uₚ² for the untwisted line. The known nonzero H₁₇ fixes a common L=H₁₇/P₁₇ for the pair. At 7 the character flips the trace. The predicted distance is |2a₇u₇ H₁₇/P₁₇|. The [interval results](interpolation.json) give a gap above 0.271 for every pair, while the off-line L and spatial gaps exceed 0.451 and 37.661 respectively. Greater precision on the same initial readings cannot distinguish these rivals. This does not make 7 the only possible intervention.

## Audit and reproduction

Use Bash with Python 3.14.4, python-flint 0.9.0, Pillow and DejaVu Sans. Run `bash replay.sh` in this directory. The checked replay took 25.76 seconds at reduced priority with one numerical thread. It keeps the stored shuffle. [Flow](flow.py) checks [opening pins](pins.json), [policy pins](policy.json), intermediate decisions, replies and the sealed final hash. The plan preceded signal generation. The target implementation was sealed after the opening had reported the number of unique laws and before any follow-up or grade. Fixed and adaptive openings were planned. The exact interpolation audit beyond the disk witnesses and the two-line inverse are retrospective. Process inputs are separated by a pipe and reader file guards. Files are local, with no claim of hostile isolation or external preregistration. OpenCode review was unavailable because managed Scratch could not identify a unique turn.

The [previous source derivation](../blind_reflection/SOURCE.md) applies with G=E₄² or E₄E₆ at weights 32 and 34. The source diagonalizes T₃ using GΔE₆² and GΔ². The reader diagonalizes T₂ using GΔE₄³ and GΔ². For the real primitive twists use the [translate and inversion identities](../blind_cusps/CUSPS.md). Translation by each residue a/q with weight χ(a) and division by the Gauss sum multiplies coefficients by χ(n). For q prime to p the extra reciprocal translation works as follows. Pick b with abq² ≡ −1 mod p for each nonzero a mod p. Send w=b/p+i/(p²q²y) first through w ↦ −1/(q²w), then through the determinant-one matrix

    ((1+abq²)/p   a)
    (q²b          p).

This matrix lies in Γ₀(q²), where the quadratic twist has trivial character. Indeed moving each translation j/q across a matrix with lower left divisible by q² permutes the residues by the square of its lower right entry, leaving the character weight fixed. The result is a/p+iy, giving the factor χ(−1)(i/(pqy))^k. Summing permutes all nonzero b. Thus the same dual coefficients (1/p−[p|n])aₙ+(p−1)a_{n/p²} apply to the twisted coefficients at split 1/(pq). When p divides q the twist has already removed every multiple.

The observer uses unmasked split 1/q with local Euler deletion. The numerical auditor shares the source eigenlines but separately integrates the unmasked function with split 5/(4q), computes the local quadratic term from aₚ²−a_{p²}, and sums the spatial Fourier series directly. The observer uses translated modular values instead. The standard normalized coefficient bound |aₙ|≤τ(n)≤n and Γ(v,x)≤2x^(Re v−1)e^(−x) for x>2(Re v−1) give the geometric tail estimates in the scripts. The latter follows by bounding the integrand at x+t with log(1+t/x)≤t/x. This is a numerical interval audit conditional on these identities, not a Lean verification of the implementation.

## The larger question

Can we recognize a common arithmetic object when the clean primes, traces and completion are all hidden? Test concurrence at one height and constancy of each recovered trace at other heights on unfamiliar sources. Include mismatched sources sharing several traces and examples where all lines coincide. If the determinant-one or reality assumptions fail, the observer must either detect that failure or exhibit a counterexample to identifiability. Recovering a point is weaker than proving a global functional equation or identifying an infinite wave.

Carrier: software_orbit
Geometry: intersect masked phase laws and challenge the remaining linear families
Tape-native loop: choose a third mask, bound both targets, separate compatible rivals, independently grade
Repro: bash replay.sh
Hardware dependency: none
