# Three questions with feedback, five without

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access

Research-Gate: diagnostic mathematical proof on twelve complete finite families and a separate post-score comparison. No tuning or new Picard bands.

**At weight 84 seven different eigenforms gave the same seven cusp readings.** The Compass separated all seven by asking at most three yes/no questions about a single complex L-value. If the entire list of questions must be fixed before any replies, five are necessary and sufficient at the same absolute error of 1/128. A single fixed direction fails even with unlimited thresholds at that error.

![Actual cuts, binary codes and optimal question counts](PROJECTION.png)

The first answer cuts the possible gas values into two groups. A later cut only needs to work in the group that remains. The purple lines would be poor universal questions. Each can be a decisive final question. The drawing uses the [actual tree](trees.json) and conservative error disks. A different code labels each leaf.

## Scope of the result

The [previous study](../blind_cusps/CUSPS.md) recovered a reflection law but needed a human to choose the extra bit on two weight-24 eigenforms. This [precommitment](PLAN.md) moved to all normalized level-one eigenforms in weights 36 through 96 in steps of 12, and their twists by the primitive character mod 4. The twist removes every even index including all powers of 2. That gives **33 base forms and 33 twists**, correlated by construction. These are holomorphic automorphic forms, separate from the earlier Gaussian Picard system.

* **Supplied** were the family recipe, modular and Hecke algebra, the old two-cusp model, an adjustable linear comparator and a single complex frequency. In classical normalization we used s=(k−1)/2+4+it, t=π/(2 log(3/2)). I chose t so that the terms at 2 and 3 are a quarter turn apart before twisting. The normalized real part 4 puts the gas safely inside absolute convergence.
* **Computed before any answer** were the complete candidate spectra, the predicted gas disks, directions, thresholds, reply trees, sufficient precision and [prime-131 predictions](held.json). The designer knew the family. The planner had no target identity, wave or supplied table of eigenvalues. It constructed policies for all twelve cases. The [previous observer](../blind_cusps/observer.py) selected which policy applied from fresh spatial data.
* **Measured** were three log amplitudes on each side of the cusp and one unit phase, then one bit per query. For a unit real vector u, a query compares u·(Re L, Im L) plus arbitrary scalar error of magnitude at most 2⁻ᵇ to a threshold. Errors may change adversarially on every call. The spatial measurements still assume very high dynamic range and 10⁻¹⁴ ticks in log amplitude and phase coordinates. Only the subsequent gas queries are binary.
* **Verified** were 66/66 identities, 170 actual binary replies, and 66/66 predictions of the normalized coefficient at 131. All members of each panel shared a single stored seven-reading record. See [transcripts](results.json). A different member of the same panel would fail the full code check. This is a closed-family identification certificate. An unmodeled form might give the same bits. The tree never proves membership in the family.

## Two different budgets

Here b is the **smallest integer** with admissible error 2⁻ᵇ for the active tree. It is also the smallest b for reading a full complex number with Euclidean error 2⁻ᵇ. A batch can choose different directions and thresholds but cannot use answers to choose them. Its column counts the minimum number of binary questions at that panel's b. Each row compares the same gas, wave family, and error model within a panel.

| Weight | Forms per panel | Active depth, both panels | Base b | Base batch | Twisted b | Twisted batch |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 3 | 2 | 6 | 2 | 8 | 2 |
| 48 | 4 | 2 | 6 | 3 | 9 | 3 |
| 60 | 5 | 3 | 6 | 4 | 9 | 3 |
| 72 | 6 | 3 | 7 | 4 | 12 | 3 |
| 84 | 7 | 3 | 7 | 5 | 10 | 5 |
| 96 | 8 | 3 | 7 | 5 | 11 | 4 |

Feedback saves questions in eight panels and ties in four. Restricting the instrument to **one** direction, while allowing adaptive thresholds, costs one extra precision bit only on untwisted weight 84. The other eleven panels tie in integer b. In particular, using 2⁻⁸ precision would also let one well-chosen axis separate all seven base forms at weight 84 by binary search. The result distinguishes precision, query count and access. If a sensor returns the whole complex number at once, a single reading suffices at the stated precision.

## How the observer derives alternatives

For k=12d the space of cusp forms has dimension d. For example, dividing by Δ and using the level-one polynomial ring in E₄,E₆ gives dimension d. The forms ΔʲE₄³⁽ᵈ⁻ʲ⁾ for 1≤j≤d give a triangular basis with unit leading coefficient at index j. The same holds with E₆² replacing E₄³. The exponent on E₄ is 3(d−j). In either basis the first d coefficients are coordinates. Use the [Hecke formula and multiplicativity](https://math.mit.edu/classes/18.783/2025/LectureNotes24.pdf#page=6)

    aₙ(Tₚ f) = aₚₙ(f) + [p divides n] p^(k−1) aₙ/ₚ(f).

[The planner](model.py) forms the integral T₂ matrix using Δ=(E₄³−E₆²)/1728. Exact polynomial sign changes in d disjoint rational intervals certify a simple full spectrum. Commuting Hecke operators preserve every eigenline. Powers of T₂ observed at coefficient one give a square matrix that is inverted over the rationals. Applied to (1,λ,…,λ^(d−1)) this recovers the normalized eigenform on that line. No simplicity conjecture is needed outside the calculated weights.

For each prime p≤127 let w=χ(p)p⁻ˢ for the trivial or mod-4 character. The predicted partial gas is the product of 1/(1−aₚw+p^(k−1)w²). The standard cusp growth argument bounds each local characteristic root by p^(k/2). Indeed, Fourier extraction at height 1/n gives |aₙ|=O(n^(k/2)), and the prime-power generating function has numerator 1, so neither pole can be canceled. Each root times w has modulus at most p^(−7/2). With P=127 the absolute log of the missing product is bounded in modulus by

    B = 2 P^(−5/2) / ((5/2)(1−P^(−7/2))).

This sums the absolute local logarithm series and dominates the prime sum by an integral over integers. Charge |partial gas|·(exp B−1) plus numerical enclosure and rounding to 10⁻¹⁵ coordinates. Give every center in a panel its largest such radius R. Every genuine infinite value lies in its assigned disk. This argument does not apply on the critical line.

## Why the binary questions and precision are optimal

Let cᵢ denote the centers. Use a split whose two groups have a projected gap g in unit direction u. The midpoint threshold has worst-case clearance g/2−R. For a fixed split the extreme projected centers are fixed on each angular interval between ties. There g is a dot product with their difference. Its maximum is either along that difference or at an endpoint perpendicular to a within-group difference. These finitely many directions suffice for every split. Sort on each and try every cut that leaves enough depth on both sides. The [recursion](geometry.py) maximizes the minimum of the current gap and both child gaps. A leaf can use the full panel's closest distance as a cap since no tree can beat that distance at its root objective. Comparisons use squared rational distances.

For one fixed direction the objective is the smallest absolute projected pair difference. Extra candidate directions occur where two such absolute values agree, perpendicular to a sum or difference of pair vectors. This exhausts the circle for disk margins. The [integer audit](audit.py) avoids relying on that search to prove the discrete b limits.

1. **Sufficiency.** Each tree node stores integers (x,y,t), comparing 2(x·Re L+y·Im L) times the tick scale to t. Divide by twice the scale times √(x²+y²) for the corresponding unit-direction threshold. Every path has strict slack at R+2⁻ᵇ. The [auditor](proof.json) checks all leaves and fixed axes. A common quarter turn preserves all three computed optima.
2. **Reply lower bound.** A binary tree of depth h has at most 2ʰ distinct leaves. The trees attain ceil(log₂ d) in every panel.
3. **Precision lower bound.** Each panel contains two centers at distance at most 2(2⁻⁽ᵇ⁻¹⁾−R). The two true values can therefore be reported as their common midpoint at one coarser bit. Projecting that midpoint supplies consistent replies to any adaptive protocol on this same observable. Even a full complex reading can be ambiguous. No restriction to forced splits is needed for the lower bound.
4. **Fixed axis.** On untwisted weight 84 the checker covers the projective circle by 12 rational slope intervals in the charts (1,t),(t,1). Each interval names a pair whose projected distance plus 2R stays below twice the error 1/128. It bounds the numerator at both endpoints and the denominator from below. No direction works there. A certified fixed direction works at 1/256. On every other panel the full-complex lower bound already suffices.

All twelve discrete precision claims concern the actual forms. A more accurate continuous angle search or a tighter Euler estimate cannot remove the obstruction at the next coarser bit.

## Could a prewritten batch do the same thing?

This was a **post-score mathematical challenge**, prompted by [the fixed-action control](../../../../../_refactor/handoffs/NEO-20261222081521.md), [the earlier Compass comparison](../../../../../_refactor/handoffs/COMPASS-20261222080744.md) and [the graph's fixed-spacing result](../../../../../_refactor/CLOCK_SPECTRUM.md). No policies or readings changed.

A single comparison may force some points to answer yes, others no, and leave the rest ambiguous. Two forms are distinguishable by a batch exactly when at least one comparison forces opposite replies. Otherwise an adversary can choose a common reply independently on each comparison. A batch thus covers pairs. [The first proof](batch.py) enumerates separating normals as above, keeps maximal sets of covered pairs and finds a minimum cover by branching on an uncovered pair. For a lower bound relax the error to ε−R at the centers. For an upper bound require ε+R. Both yield the same count in every panel.

[The second proof](verify_batch.py) enumerates ternary assignments independently. Discard assignments if segments joining members of opposite groups intersect, or if a member is within 2(ε−R) of a segment in the other group. A unit projection cannot expand this distance. Retaining even some impossible assignments only helps a hypothetical shorter batch. Exhaust every combination one shorter than the claimed minimum. None covers every pair. Then verify the [explicit questions](batch.json) at ε+R.

## Scoring independence and limits

[The wave source](waves.py) builds Δ using the Euler pentagonal expansion of the eta product, uses the E₆ basis and isolates T₃ eigenvalues by independent polynomial brackets. A spectral projector applied to the last basis element gives each wave. Nonzero normalization is verified. The source evaluates spatial values via lattice invariants and the modular discriminant. The primitive twist is (f(z+1/4)−f(z+3/4))/(2i). Its inversion scale is 16 and phase −1 by the [earlier translation proof](../blind_cusps/CUSPS.md), which also works for this primitive character. The untwisted phase is +1. This is the familiar [Fricke and Mellin relation](https://math.mit.edu/classes/18.786/2024/LectureNotes14.pdf).

[Scoring](score.py) uses a separate Dirichlet sum through M=1024. Since |aₙ|≤d(n)n^(k/2)≤2n^((k+1)/2), the omitted absolute tail is at most 1/M². Every such disk fits inside its predicted Euler disk. The routing code receives only a panel, a complex ball and its bound. It emits a branch using the prewritten thresholds with both extremes of every scalar error certified. Only then is the independent untwisted a₂ compared to the chosen label. For twists this hidden untwisted value is used by the grader alone. No untwisted trace enters a twisted gas response.

The [extra forecast](predict.py) extended the basis to 131 after sealing the sensors, before scoring. The first attempt to bound the **raw** coefficient to 2·10⁻¹² failed at the existing root precision. We kept the failure and instead scored χ(131)a₁₃₁/131^((k−1)/2) to absolute 2·10⁻¹². The large raw coefficients have a different scale. This checks identification against unused arithmetic from the same forms. It is not evidence that prime 131 was absent from the full gas or freely predicted outside the family.

The [sealed trees](trees.json) are generated under a file-open guard. The independent scorer checks the policy digest, prediction digest and old observer digest. Planning and scoring share definitions, one author and python-flint. The host computes the whole complex value in order to emulate the binary instrument. No claim of physical cost reduction, learned modular algebra, or discovery of the frequency. OpenCode lacked a managed Scratch allocation for this turn. No external review or Lean proof.

## Replay and next falsifier

Use python-flint 0.9.0 and Pillow 13.0.0 with DejaVu Sans. From this directory run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in plan predict score audit batch verify_batch plot
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

Planning, withheld prediction, scoring and integer audit replays took 0.20, 0.13, 2.66 and 0.10 seconds respectively. Peak reported memory was 39,176 KiB. Batch construction and verification took 0.26 and 0.18 seconds. These counts exclude software installation, earlier derivations, and physical readout. The comparator coefficients, catalogue construction and storage of a shared tree are additional resources.

**Next falsifier.** A decision tree that always picks a leaf can silently accept a wave outside the catalogue. Ask which withheld observation can falsify the whole candidate family and when finite observations permit an impostor. The earlier [Euler obstruction](../global_compatibility/GLOBAL.md) warns against claiming unrestricted certification.

Carrier: software_orbit
Geometry: robust binary cuts and projected separation of finite arithmetic spectra
Tape-native loop: construct Euler disks and test their predicted separations with spatial and Dirichlet observations
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
Hardware dependency: none
