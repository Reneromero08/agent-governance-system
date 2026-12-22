# Study 287. Which invariant should Compass measure next?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify287.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose the next single-source falsification measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures

Research-Gate: diagnostic closed negative transfer test and retrospective coverage certificate

**The weight update changed the policy. Its choices were too uniform to beat a simple rule.** With 684 one-query decisions Eigenbuddy gained eight exclusions over the inherited checkpoint, yet lost eleven to testing the largest absolute mean and 27 to a fixed covariance chosen in hindsight. It picked 5 × 13 in 666 cases. On the second panel it always picked that test.

**The most successful single test was dispensable in both minimum sets.** The same four measurements together cover every mixture that any one of the six can resolve. Each of the four has a witness on each panel where every other measurement fails. This result came from the audit after the choices were sealed.

![Choice frequencies, coverage and the lone surviving interval on 49 and 46](CHOICE287.png)

## What was learned

The [plan](../../../../../_research/gates/primon-invariant/001.plan.json) was committed at `f79d18301`. The [choices](sealed287.json) and [reader](relay287.holo) were committed at `6ad6e6a47` before scoring. We used the same 76 numerical levels as [286](STUDY286.md). No spectral search. We specified a new problem, six available tests and a 99% primary plus 1% secondary mixture. The learner saw three mixed means and their widths, rounded for the network. It received no IDs, unmixed values, product readings or product widths at decision time. It learned to choose among supplied tests.

[choose287.py](choose287.py) opened the native 538-parameter Eigen reader from Study 286. That checkpoint learned a different task on levels 0–37. Using those same 38 training levels, we drew two different tests per ordered pair without replacement. Each update targeted a binary reward from the [interval verifier](instrument287.py). A success means the reported interval rules out the single-partner relation. A failure means abstain. There were 2,812 updates on 1,406 cases in one pass. The sham restored the same weights and permuted the same rewards. The learned reader changed 11 tensors. Reloading its 13,655-byte checkpoint reproduced its actions, then we restored the original weights. No live shared model was modified.

| First-query exclusions | 38–56 | 57–75 | Total |
|---|---:|---:|---:|
| Learned | 277 | 259 | 536 |
| Restored Study 286 | 274 | 254 | 528 |
| Shuffled reward | 258 | 216 | 474 |
| Uniform seeded choice | 275 | 255 | 530 |
| Narrowest visible mean product | 233 | 230 | 463 |
| Largest absolute mean, then variance | 281 | 266 | 547 |
| Best constant in hindsight, 5 × 17 | 285 | 278 | 563 |
| Any successful test in hindsight | 325 | 338 | 663 |
| Directed cases | 342 | 342 | 684 |

Against the restored checkpoint, learning gained 59 cases and lost 51. Against 5 × 17 it gained 50 and lost 77. The [paired ledger](pairs287.json) missed the required three-case advantage on both panels. [STOP_LOCAL_TUNING](../../../../../_research/gates/primon-invariant/001.result.json). A single seeded trial on a finite census supports no general learning curve.

**Budget.** One coefficient means one distinct interval delivered by a simulated sensor, regardless of how often the replay code looks it up. Each decision costs three visible coefficients plus two product coefficients. The learned reader scores six actions for one verified test. The training tape costs 9,842 coefficient deliveries, reused for the sham with another 2,812 updates. The restored reader needs the prior checkpoint. Direct rules require no training. The held-out test uses 3,420 deliveries per policy. The audit shares the same three means and opens all twelve products per case (10,260 deliveries), plus 1,140 on the singles. The best fixed arm costs five per case once chosen, with selection charged to that retrospective audit. Prior inversion, checkpoint construction, model scoring, serialization, independent rational replay and plotting are additional work. We make no wall-time or live acquisition claim.

## Two kinds of variation in one arithmetic object

Write C for a normalized even coefficient and μᵢ = C(pᵢ) at Gaussian primes 2+i, 3+2i, 4+i, labeled by norms 5, 13, 17. In the conditional model of [280](STUDY280.md), averaging conjugate products cancels the branch split d. The diagonal needs a unit correction from the prime square. Define

    Pᵢⱼ = C(pᵢ pⱼ) + δᵢⱼ
    Rᵢⱼ = C(pᵢ conjugate(pⱼ))
    K = (P − R)/2                D = (P + R)/2 − μ μᵀ.

For one partner K = d dᵀ and D = 0. For any convex mixture of such partners, linearity gives

    K = E[d dᵀ]                  D = E[μ μᵀ] − E[μ] E[μ]ᵀ.

This separates variation within conjugate branches from variation between sources. With weights 1−w and w, setting v = μᴮ − μᴬ gives D = w(1−w) v vᵀ. Thus D has rank at most one and Dᵢⱼ² = Dᵢᵢ Dⱼⱼ. More generally its rank is the dimension of the affine span of the positively weighted means, because a direction has zero variance exactly when all projections agree. Rank r requires at least r+1 affinely distinct sources under the model. Identical means can hide arbitrarily many sources.

This also suggests a cheaper **joint** observable. P − μ μᵀ = K + D takes just the unreflected product per entry. In three coordinates, two partners give

    det(K + D) = w²(1−w)² det[dᴬ, dᴮ, v]².

Factor the matrix as X Xᵀ with the three columns scaled by √(1−w), √w and √(w(1−w)). This identity is independent of either branch orientation. Zero volume can mean coplanarity, even with two sources. The determinant is a theoretical diagnostic, outside the frozen comparison.

The [verifier](verify287.py) widens every mixed coefficient by 0.0001 on both sides and uses exact integer endpoints, including squares spanning zero. It also recomputes all 4,104 entries with rational arithmetic and checks overlap with the predicted rank-one entries from unmixed means. All agree entrywise. This does not certify a simultaneous realization of all intervals. No single-source exclusion on 456 single controls. The arithmetic is exact conditional on the supplied enclosures and model. An instrument fault can also break the identity. These results establish neither source attribution nor existence of new infinite waves.

## The least set of measurements

For each case let W contain all tests excluding zero. An empty W is unresolved. A menu covers the resolvable cases exactly when it intersects every nonempty W. If W has one member that test is compulsory. If all compulsory tests together cover, they are the unique least set under inclusion. This proof needs two passes through the incidence data. [witness287.py](witness287.py) checks it against independent subset enumeration and rejects a counterexample where compulsory tests leave a gap.

| Compulsory test | Only success on first panel | Only success on second panel | Exclusive cases |
|---|---|---|---:|
| Variance 5 | 41 → 56 | 66 → 64 | 6 |
| Variance 13 | 40 → 44 | 61 → 58 | 11 |
| Variance 17 | 42 → 48 | 58 → 64 | 8 |
| Covariance 13 × 17 | 49 → 46 | 61 → 72 | 2 |

The arrow points from the 99% source to the 1% source. No smaller set can cover either panel. The same four tests cover the 127 avoidable misses. Another 21 cases have no successful individual test. Even the strongest common replacement for the misses, variance 17, rescues only 92. Buying all four tests would cost eleven coefficients including shared means. The 663 figure is a ceiling for this one-entry verifier with hindsight, never an achieved five-coefficient policy.

**Why cross terms matter.** Exact covariance cannot exceed the larger variance in magnitude. With ideal absolute detection thresholds t, a cross term can be the sole success over its two diagonals only if tᵢⱼ < √(tᵢᵢ tⱼⱼ), by the rank-one identity. The actual asymmetric intervals have unequal precision. In 49 → 46 the 13 × 17 interval is approximately [0.001112, 0.032695] while every diagonal interval contains zero. In 61 → 72 the decisive covariance is negative. Three cases across both panels require some cross term.

**A limit on choosing from means.** In the unrestricted local moment model take source means −v and 99v. Their visible 99:1 mean is always zero, while D = 99 v vᵀ. Taking v along each coordinate in turn gives identical initial observations and three disjoint winning actions with exact sensors. A randomized one-test rule has worst-case success at most 1/3 on these three possibilities. Rescale v arbitrarily. This proves a limitation of mean-only routing in that larger model. No such exact visible collision occurred within either archive panel. Global arithmetic may restrict the possible v.

## Shared acquisition record

The [Compass reward experiment](../../../../../_refactor/handoffs/COMPASS-20261222000922.md) asks which rivals return if a measurement is erased. Here the sole rival is the single-partner identity. Join [events287.json](events287.json) to the sealed choices by directed pair. Each event records the action, cost, reply, exclusion interval, decision, rival revived on erasure and all valid alternative actions in hindsight. The scale for visible and reply endpoints is 10¹⁸. The interval denominator is twice its square. Each panel had 342 distinct visible contexts, so pathwise substitutions cannot establish generalization.

The part worth sharing across the Lab is the separation of proposal, independent verification and witness coverage. A learner can rank tests. A verifier can veto a claim. A separate check can protect rare indispensable measurements against pruning by average reward. Future transfer needs a new mechanism and fresh cases. A concrete prediction is that a sensor revealing relative product precision before choice can distinguish worlds that the means alone leave tied when those precisions differ. The information and cost of that sensor must be counted.

## Replay

From this directory with managed disk scratch and the repository Python environment, run `bash ../compass_cpu.sh SCRIPT --check` for `choose287.py`, `verify287.py`, `witness287.py` and `plot287.py` in order. CPU, one numerical thread, PyTorch 2.13.0+cpu. The verifier can independently grade the sealed decisions without training.

Carrier: catalytic_tape
Geometry: within-branch and between-source covariance
Tape-native loop: choose a hidden pair of products, check the reply and restore the parent reader
Repro: bash ../compass_cpu.sh verify287.py --check
Hardware dependency: none
