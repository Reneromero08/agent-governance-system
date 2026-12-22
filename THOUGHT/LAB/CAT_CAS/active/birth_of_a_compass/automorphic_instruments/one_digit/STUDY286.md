# Study 286. The same arithmetic in three views

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms

Research-Gate: diagnostic closed-archive reconstruction and interoperability check only

**The shared object we recovered is a pair of local Hecke responses at each of three Gaussian primes, with one common choice of branch labels.** Both odd readers predicted all 456 mixed even coefficients within 0.03 of both interval endpoints. Only 454 of 456 individual weights passed that criterion. The clearest link to the infinite series comes from reversing the experiment. Each of eight normalized angular readings separates all twelve levels covered by the earlier wave arguments, even after including the infinite tail.

![Interval separation at one site and tests of mixed products](TRIAD286.png)

## What is common

Use the conventions of [273](STUDY273.md#4-from-local-prime-operators-to-an-infinite-wave) and [280](STUDY280.md). Assume a simple unit-invariant odd eigenline with nonzero anchor at a = 2+i and its normalized even partner. The joint Hecke eigenvectors on their span are exchanged by reflection. At p in {2+i, 3+2i, 4+i} the two weights are μₚ ± dₚ. Take dₐ positive. C denotes the even Fourier coefficient with unit coefficient one. W is the odd coefficient with W(a) = 1. For two different prime directions p and q,

    μₚ = C(p)                       W(p) = dₚ / dₐ
    C(pq)   = μₚ μ_q + dₚ d_q       W(pq)   = W(p) μ_q + μₚ W(q)
    C(p q̄) = μₚ μ_q − dₚ d_q       W(p q̄) = W(p) μ_q − μₚ W(q).

These follow by multiplying the two eigenvalues and taking their normalized sum and difference. The conjugate direction changes the sign of its d. Thus the average of the even products tests the means, while their half-difference Kₚq measures a shared orientation.

    Kₚq = dₚ d_q                  Kₚₚ = (1+C(p²)−C(p p̄))/2
    Kₐₐ K_bc = Kₐb Kₐc            dₚ = Kₐₚ / √Kₐₐ.

**The means and K completely describe this finite pair up to common exchange** when Kₐₐ is positive. Any other real vector with the same outer product must have the same anchor magnitude. Its other entries then follow by division. Changing every sign together preserves all the normalized observations. Changing only one sign usually changes the mixed products. The [audit](audit286.json) checks common exchange for both readers on 1,216 local complex-product values. The two branches can belong to one physical level. The positive moment counterexamples of [279](STUDY279.md) still rule out inferring a unique global dimension from finite agreement alone.

## Three views and their dependence

The [plan](PLAN286.md) was frozen at `3101805cd`, the [two predictions](sealed286.json) at `b0bb27b6f` before grading. The archive, the 5 and 13 example and related cross-products were familiar. These are computational holdouts on the same 76 levels. The project supplied the Hecke model, primes, normalization and arithmetic identities. No new band or independent population was used.

1. **Gas.** Replay [252](TRANSFER252.md) on 1,535 centered log magnitudes per level, order 64, real part 4, radius 68. Recover the prime weights in a common frame. These data came from an extended odd wave fit. They include mixed terms. Below we also construct actual local Euler products from the inferred weights.
2. **Complex angular series.** Before rendering, [blank 24 odd modes](predict286.py) whose norms contain two or more of 5, 13, 17, including the complete shells 65, 85, 221. Verify restoration of the borrowed array after rendering. Use the radius-23 odd fits from 271 and 272. For orders k = 4,8 take 2,048 complex samples each at s = 3+it, t = 0,…,2047. The decoder receives complex values and public frequencies. It solves for 145 retained norm shells. The time matrix has condition number 6.89 and the maximum reconstruction residual is 4.38 × 10⁻¹⁴. This is a masked finite transform with phase and known normalization.
3. **Spatial.** The even inversion of 280 supplies 110 interval coordinates per level. It used a separate spatial parity calculation on the same spectral windows. Its inputs differ from those of the odd readers. The historical odd estimates share seeds and Fourier machinery. Agreement across these views is weaker than validation by independently collected observations.

The normalized angular sum is

    G_k(s) = Σ W(z) sin(k arg z)/sin(k arg a) · (N(z)/5)^(−s/2),

over the open octant. This uses the odd angular convention of [Study 272](STUDY272.md). Multiplying an index by a unit does not change W, while conjugating it negates W. At norms 5, 13, 17 and their squares there is one contributing folded direction each. At norm 125 the two angles resolve a³ and 5a. The prime recurrence gives

    μₚ = W(p²)/(2W(p))             dₐ² = W(a³) − 3μₐ² + 2
    W(a³) + W(5a) = W(a²)² − 1.

The last identity cancels the splitting scale. Its largest residual was 1.06 × 10⁻¹². The decoder refused no levels. This exact-data reconstruction can become ill-conditioned near a zero odd response. We did not test noisy complex sampling.

## Where the reconstruction passed and failed

The [score](score286.json) counts a point estimate as passing an interval only when the farther endpoint is within 0.03. For a point target the same absolute tolerance applies. All scores below use known alignment of records across levels.

| Test | Gas | Masked complex | First 12, each |
|---|---:|---:|---:|
| Mixed even coefficients | 456/456 | 456/456 | 72/72 |
| Odd mixed coefficients vs radius-23 fit | 456/456 | 456/456 | 72/72 |
| Individual weights vs spatial bounds | 454/456 | 454/456 | 72/72 |
| Relative signs | 228/228 | 228/228 | 36/36 |
| Mixed even, prime means alone | 20/456 | 20/456 | 12/72 |
| Mixed even, opposite pairing per edge | 12/456 | 12/456 | 8/72 |
| Mixed even, cyclically shifted levels | 6/456 | 6/456 | 2/72 |

The two readers' corresponding individual weights differ by at most 0.004902. Their worst mixed even errors were 0.021850 and 0.021845 rounded up. A simple spatial estimate using diagonal magnitudes and the complex reader's signs also passes 456/456. There is no demonstrated need for a learned fusion layer here.

**The two misses were both on level 49 at norm 17.** Each reference interval is about 0.09876 wide, so no point can lie within 0.03 of both ends. The measurements leave too much uncertainty to award those points. On levels 7 and 56 the norm-17 squared split contains zero. The initial verifier wrongly required a strictly positive lower bound on every square. We intersected with the mathematical nonnegative range and kept zero. The mixed edges resolve orientation independently. The predictions and tolerance stayed fixed.

All 228 mean-product residual intervals and all 228 two-index rank residuals contain zero. Every sign triangle is positive. As a further check, withholding K_bc and computing Kₐb Kₐc / Kₐₐ gives the right sign and interval overlap on 76/76. This verifies a necessary consistency relation. Applying the 5,13 mean-product residual to equal mixtures excludes a single pure partner on 2,815/2,850 interval pairs, including 66/66 among the first twelve. It excludes none of the singles and all 76 cyclic mismatches. The other 35 mixtures remain unresolved by that screen.

## Back to complex values

The [reverse check](reverse286.py) has two parts. Both use t = 0, 7, 31, 127 and k = 4, 8. These numerical comparisons include exploratory controls.

* Build two local products over the six Gaussian directions. For each factor set X = N(p)^(−s/2) exp(±ik arg p) and use 1/(1−weight·X+X²). Subtract the two branches and divide by 4i dₐ sin(k arg a) 5^(−s/2). At real part 3 compare with the odd series restricted to norms supported on the same three rational primes through radius 23. The median complex error was 0.001041, maximum 0.010704. A shifted comparison had median 0.5942. The product beat the unit-only prediction at all 608 sites. The product includes higher powers beyond the finite reference. This check omits all other primes.
* In the other direction, use the even archive to obtain odd W through norm 125 via [280](STUDY280.md). Predict G at real part 10 from the coordinate midpoints of the ratio boxes. Against the full numerical radius-23 fit the median complex error was 1.57 × 10⁻⁷ and worst 0.00010123. Cyclic shift gave median 0.04966. The prediction beat the unit-only reference on 608/608. This is numerical agreement on reused fits.

### A statement about the infinite series

[Ball arithmetic](balls286.py) with 160-bit precision treats the first twelve windows separately. It inherits the earlier occupancy, simplicity, growth and partner inversion arguments from 270, 271 and 280. We checked their archived inputs and did not redo the underlying eigenvalue proofs. With |W(z)| ≤ R√n/2 for n = N(z), the omitted contribution at real part 10 is bounded by

    5⁵ R / (2 |sin(k arg a)|) · [Σ_{125<n≤1024, octant points} n^(−9/2) + 1/(3·1024³)].

There are at most √n folded directions at each n, so the final term bounds the remaining sum by an integral. Add the weighted interval half-widths through norm 125, complex rounding error and display-grid rounding. The [96 disks](balls286.json) have maximum radius 0.001474 rounded up. Exact integer comparisons show **all 66 pairs disjoint at each of the eight sites**. At k = 4, s = 10 the closest pair is 5 and 11. Its gap 0.001262996634511 still permits an additional absolute error of 0.00063 per observation.

This statement identifies members of a known twelve-element catalogue with calibrated values. It applies to the full normalized odd angular series in its convergent region. It does not establish uniqueness among all automorphic forms, an extension to the critical line, identification with unknown gain or a physical observation. The other 64 levels remain conditional. The bounds and local studies share mathematical assumptions.

## Connecting Compass and Eigenbuddy

The [relay](relay286.py) imports the actual [Compass Eigen implementation](../../knowability_reports/reflex.py), including NativeEigenCore. It runs a separate 538-parameter instance with seed 286 on CPU. Each pair receives two gas feature vectors and a query token. The target is the measured sign of the even product difference. The product sign itself is withheld from the network. The first 38 levels supply 114 updates. Freeze for 114 edges on the remaining 38. The [checkpoint](relay286.holo) is 13,560 bytes. Its core weights changed, its reloaded outputs agreed exactly and the starting state was restored. No live shared weights changed.

| Predictor | Correct signs | Mean squared error |
|---|---:|---:|
| Initial weights | 58/114 | 0.251652 |
| Updated, then frozen | 56/114 | 0.249549 |
| Sign of the gas difference product | 114/114 | 0 |

[Results](relay286.json) show a working update path and no accuracy gain. The small squared-error change has no independent validation. We stopped here with no retuning of the Compass lane.

**Lab integration proposal.** Share the experiment record first. Record the source packet, normalization, admissible symmetry, withheld quantities, prediction, interval check and cost. Have Eigenbuddy suggest which measurement to buy, Compass choose or abstain, the arithmetic verifier grade the sealed prediction, and the existing .holo path retain or roll back the change. Compare with a frozen policy and a direct uncertainty rule at equal cost. Give a learning system credit only when removing its update loses a verified distinction. Preserve shared provenance so two transforms of one fit cannot vote as independent witnesses.

## Replay

Run `bash ../compass_cpu.sh SCRIPT --check` here in order for predict286.py, verify286.py, reverse286.py, relay286.py, balls286.py, audit286.py and plot286.py. Use managed disk Scratch, the Lab Python environment, python-flint 0.9.0, PyTorch, NumPy and Pillow. The [audit](audit286.py) checks the source order, dependencies, checkpoint, label exchange and disk clearances. Plan commit 3101805cd and prediction commit b0bb27b6f precede grading. No new FormalGen or Lean proof.

Carrier: catalytic_tape
Geometry: symmetric prime means and a common conjugate difference line
Tape-native loop: mask mixed shells, decode, restore and verify the withheld coefficients
Repro: bash ../compass_cpu.sh verify286.py --check
Hardware dependency: none
