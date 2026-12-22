# Study 305. Which relationships survive the measurement?

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar

Research-Gate: diagnostic fixed falsification pass. Mixed result. No optimization or promotion.

**The first observable relation depends on the world and on which associations the instrument keeps.** The same double rotation gave orders 5 and 20. The phase arm failed one strict control. The Picard arm passed. The two-branch forecast matched both grids on 18 levels, but one level still admitted the three-branch alternative.

![Phase pooling and separation between two branch forecasts](PHASE305.png)

[Plan](PLAN305.md) at 82e256f82 · [Low forecast](forecast305.json) at abc424bc2 · [Calibration](phase305.json) · [High shells](high305.json) · [Grade](score305.json)

## One question, two measurement languages

If a positive measure has E|f|² = 0, then f vanishes almost surely. In a chosen basis, the averaged products of basis functions form a Gram matrix. Its null vectors give such f. For phases, compare a character with a constant. For one real weight, compare a monomial with combinations of lower powers. In either case an observed near-zero is conditional on the error model. The words, their costs and the information needed to form their products matter.

The AGS graph's Picard memory led back to the [304 card](../../../../../_refactor/handoffs/PRIMONSWARM-20261222054309.md) and its request for an error bound. The [Compass handoff](../../../../../_refactor/handoffs/COMPASS-20261222060318.md) warned that a supplied chain can make every strategy appear to discover the same thing. Here the two systems share the mathematical criterion. They use separate implementations. This study does not train one agent on the animation and transfer weights to the waves.

## A. What happens when you forget whose phase it was

Use the two unit phases of the supplied plate with initial angles π/4, without perspective projection. The author knew the plate's law. The [solver](phase305.py) gets rows of paired complex values in random order. It knows neither time nor rates nor the offset group. It evaluates 1,640 characters uᵃvᵇ through order |a|+|b| = 40, identifying conjugate words. It tests for a constant value through 1−|mean| ≤ 10⁻¹⁰. The two grids have 521 and 601 base samples, with a time origin shift on the latter. The raw tables have 1, 4 or 16 copies per time. This is a search over the plate's equations, without inferring hidden coordinates from the rendered movie.

| Clock and offsets | First lock | Order |
|---|---|---:|
| 3:2 tracked | (2,−3) | 5 |
| 3:2 four time translates of that track | (2,−3) | 5 |
| 3:2 four equal quarter shifts on both planes | (8,−12) | 20 |
| 3:2 all 16 vertices pooled | (8,−12) | 20 |
| Reflected and exchanged, −2:3 | (3,2) | 5 |
| 5:3 tracked / pooled | (3,−5) / (12,−20) | 8 / 32 |
| 7:4 tracked / pooled | (4,−7) / none through 40 | 11 / 44 predicted |
| Shuffled second coordinate / random independent phases | none / none | through 40 |

With integer rates r,s, time averaging requires ar+bs=0. The primitive relation is (s,−r)/gcd(r,s). The offsets must also leave the character fixed. For the tracked 3:2 vertex the value is exp(−iπ/4). On all vertices it takes four equally frequent values. Their first three powers cancel. The fourth power is −1. Exactly four different orbits of four vertices occur because adding (3,2) modulo 4 preserves each relation class and cycles all four members. The wireframe returns every three seconds in the 12-second clip while a particular vertex takes twelve. The four-time-translate and joint-shift cases have identical sample counts but different observable orders.

**The cost depends on retained groupings.** For a tracked ordered stream, adjacent ratios recover the rates under a no-wrap condition. Even without vertex names, taking each plane's fourth power within a frame and comparing successive frames recovered 3 and 2 to 5.1 × 10⁻¹⁴. Order 20 applies to pooled, time-blind single-sample moments. The 2D shadow does not automatically supply those complex observations.

**Registered miss.** 11 of 12 case tables passed the strict two-grid test. The explicit 17-frame alias on 7:4 gave (3,−1), rejected on remeasurement. The 23:19 above-cap case also aliased, unexpectedly. Its true first order is 42. Each grid produced two spurious locks. The leading ones obey 23×21+19×2=521 and 23×22+19×5=601. The reported common-key error is zero by default for an empty intersection. It is not evidence of agreement. The required individual grids failed, so the phase arm stays failed.

For exact uniform grids, a spurious common lock would require ar+bs to be divisible by lcm(521,601)=313121. Its absolute value is at most 40×23=920 here. Thus every lock surviving both grids is genuine within this bounded integer-rate family. This retrospective explanation supplies a sampling criterion without rerunning the study. It gives no guarantee for unknown unbounded or nearly commensurate frequencies.


## B. Do the new wave readings admit the predicted support?

The anchor is the Gaussian prime 3+2i and its conjugate, of norm 13. Let A,B be their exchangeable real weights under the even-orbit convention. The supplied grammar maps an orbit (j,k) to E[Uⱼ(A)Uₖ(B)] with U₀=1, U₁=x and Uⱼ₊₁=xUⱼ−Uⱼ₋₁. The spatial reader receives no such formula. The joint law interpretation requires a positive mixing measure with these moments. This is an assumption to test for consistency. An exact realization is not established.

At norms 13 and 169, the three low orbits on grid A give the mean μ, marginal variance v and covariance c. Diagonalizing the centered product matrix picked a near-null line A+B=2μ on all 18 levels. The smallest eigenvalue was within 2.85 × 10⁻¹⁰ of zero. The [forecaster](forecast305.py) uses that line and a nonzero half-gap g=√((v−c)/2). It proposes the smallest symmetric law (μ+g,μ−g) and its reflection. The assigned rival uses contrast D=(A−B)/2 equal to zero half the time and ±√2 g a quarter each. They have identical moments through order three. The support models were supplied. The numerical covariance and polynomial coefficients were learned.

[Acquisition](acquire305.py) on 18 prior [paired centers](../picard_four303/centers303.json) uses 28/30 radius cosine bases and 53/58 spatial resolutions as in [304](../picard_split304/STUDY304.md). The low shells are inside the fit. Both new shells are outside. Each stage rebuilds the fits from the centers. Direct triangular projection and mirrored cosine transform use different heights and grids, sharing the Picard model. Each new shell also passed the no-fold blank test. No new eigenvalues were sought.

| Held-out test | Observed |
|---|---:|
| Norm 2197, two orbits per level, both models fit | 18/18 |
| Norm 28561, three orbits per level, minimal pair fits | 18/18 |
| Both grids resolve the pair from the specified rival | 17/18 |
| Level labels rotated by one, matches | 0/18 |
| Worst absolute error of five predicted readings | 2.076 × 10⁻⁹ |
| Largest raw difference across grids | 1.114 × 10⁻⁹ |
| Pure-power comparator using only μ and v, worst error | 2.088 × 10⁻⁹ |

The high shells give 90 new real orbit answers per grid. In [verification](verify305.py) the marginal moments are 1, u₁, u₂+1, u₃+2u₁ and u₄+3u₂+2 from pure orbit measurements uⱼ. For each degree 1,2, solve the least-squares normal equations for the monic polynomial with smallest expected square. The first supported polynomial was quadratic for every level on both grids. The recovered roots agreed with the low prediction within 9.16 × 10⁻⁸. The computed squared residual ranged from −1.57 × 10⁻⁹ to 4.64 × 10⁻⁹. Small negative values expose floating and reconstruction error. No exact positivity certification follows. The simpler marginal comparator ties for the pure-power task. The joint test adds evidence about how the two roots are paired.

For all three degree-four orbits the absolute forecast separation is exactly g⁴. The leading term changes by ±g⁴ and the lower terms agree. With independent ±10⁻⁵ tolerance the design threshold is g > (2 × 10⁻⁵)^(1/4) ≈ 0.06687. Zero-based level 8 had g≈0.03620 and signal 1.716 × 10⁻⁶. Both predictions fit even though the numerical error was far smaller. The next smallest signal was 0.00010512. The control threshold was left unchanged. Arbitrarily weak additional branches remain possible at finite tolerance.

## C. A bound that accounts for imperfect earlier readings

Fix a real target μ and a positive gap g. Write L=E[(A+B−2μ)²] and J=E[(D²−g²)²]. If both are exactly zero, the law is supported on the proposed pair and its reflection. Exchangeability and g>0 give equal masses. This works for arbitrary positive real mixtures. The minimum squared Euclidean distance from (A,B) to the two assignments is (A+B−2μ)²/2 + 2(|D|−g)². Its expectation satisfies

    mean squared distance ≤ L/2 + 2 min(√J, J/g²).

Use (|D|−g)² ≤ |D²−g²| and divide by (|D|+g)² for the other inequality. Write a,b,t,u,h,q for orbits 10,20,11,40,31,22. Expanding the recurrence gives

    L = 2(b+1+t) − 8μa + 4μ²
    E[D²] = (b+1−t)/2
    16 E[D⁴] = 2u − 8h + 6q + 18b − 16t + 10.

If each input moves by at most ε, upper-bound L and J by adding (4+8|μ|)ε and (50/16+2g²)ε to their readings. The targets are fixed at the forecast values, so true means and covariances may change. The bounds hold simultaneously and allow correlated errors. At ε=10⁻⁵ the resulting RMS upper bounds range from 0.00961 to 0.10587 across grids and levels. These are conditional sensitivity bounds, not rigorous numerical error enclosures.

**Connection with the four-prime theorem.** In the common moment model of 304 let Xᵢ=Dᵢ/dᵢ and anchor at a with |dₐ|=g. Then for its four-cycle,

    E min_{s=±1} Σᵢ (Xᵢ−s)² ≤ 8W + 8 min(√J/g², J/g⁴).

To see this, sum distances squared to the anchor. Its two neighbors cost at most the full edge energy. The opposite vertex costs at most that same energy by averaging the two length-two path bounds. The expected edge energy is at most 2W. Going via the anchor to its nearest sign costs at most twice the total anchor distance squared plus eight times the anchor's squared distance to a sign. This proves the inequality. It explains why a very small anchor gap can defeat propagation even with excellent synchronization. This is an analytic corollary only. No common normalization or interval enclosure for all older 304 inputs was fitted here. A disconnected graph, unrelated coordinates, or a mixture outside the real positive model need separate treatment.

## Audit and replay

The two-wave example is an application of a common search principle. It does not establish a 3:2 resonance between distinct prime logs, a physical black-hole measurement, or an extension to infinitely many primes. [A separate Compass result](../../../../../_refactor/handoffs/COMPASS-20261222061935.md) also found two laws agreeing through three-input counts. The analogous question is which higher-order response is large enough to be worth measuring.

The [guard](guard305.py) pins the center digest, only lets the forecaster open the low data, and denies both spatial acquisitions access to archived coefficients, forecasts and scores. Stage hashes are checked in the grader. The known angular pairing and Hecke dictionary enter interpretation. No held-out values were supplied to the forecaster. The high stage ran only after the forecast commit. The audit protects against ordinary Python file mistakes in this workflow, without adversarial isolation. The two grids share centers and a numerical method. Neither their agreement nor the mpmath checks certify a true infinite eigenfunction.

The host Scratch manager rejected attribution, so OpenCode stopped before dispatch. No delegates ran or received inputs. The work used direct single-threaded execution and tracked outputs, with no temporary files. The first low acquisition was discarded after 28.34 s because the guard denied Python's implicit bytecode lookup. Compiling the explicitly permitted source bytes solved this without granting an additional read. The first phase serialization failed after 0.91 s on a NumPy Boolean. The only phase change after the forecast commit casts it to a Python Boolean. No fit or threshold changed.

Original measured wall times in seconds were phase 4.92, low 24.97, forecast 1.10, high 63.00, verification 0.37 and chart 1.11. Replays took 0.71, 16.63, 0.54, 51.65, 0.39 and 0.34 respectively. System load varies. Peak job RSS 159,432 KiB. Each complete spatial pass used 72 fits and 120,927 folded points per level across the four shells and both grids. Prior spectral discovery, source review, software setup and Git hooks are outside these costs. No speed or autonomous strategy claim.

Run from this folder with the repo Python 3.14.4 environment, NumPy 2.5.1, SciPy 1.18.0, mpmath 1.3.0, Pillow 13.0.0 and DejaVu Sans. Byte equality is environment specific. A successful replay reproduces the negative control result too.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
    for step in phase low forecast high
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error guard305.py "$step" --check || exit 1
    done
    python -B -O -W error verify305.py --check
    python -B -O -W error plot305.py --check

Carrier: software_orbit
Geometry: vanishing moments under projection and mixing
Tape-native loop: replay sealed measurements and compare output bytes
Repro: python -B verify305.py --check
Hardware dependency: none
