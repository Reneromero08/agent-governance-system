# Study 282. Where did the second wave enter?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify282.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a causal intervention from anonymous calibration responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with two phase switches
Research-Gate: diagnostic synthetic intervention on prior records, no hardware or external transfer claim

**A phase change can locate a fixed injection between two switches.** Starting with anonymous calibration responses, the Compass chose to turn both switches together in a six-frame sequence. The upstream wave keeps its sign while the contribution added between them changes sign. In the 1% replay the reader classified all 5,700 genuine presentations and detected all 5,700 fixed injections. An injector following the first switch produced exact copies of all 5,700 genuine records.

![Intervention and ordered-pair replay](PHASE282.png)

## What the learner received

We supplied a simulated pair of reversible sign switches bracketing a summing point, two separately accessible calibration inputs, the linear disturbance model, an isolation objective and a search over command sequences. The [designer](design282.py) saw four settings encoded by two bits and eight exact pilot numbers. No wave profiles, spectral parameters or examples of failures entered the search. It generated the schedule and the linear contrasts. Access to those switches and pilots is a new assumption. The [plan](PLAN282.md), code and [sequences](frozen282.json) were committed at `744483b35` before scoring. The 76 spectra are reused, with no new bands, physical intervention, inversion or fresh test population.

At each of [Study 281](STUDY281.md)'s 46 signed coefficient addresses let A and B be the same two normalized even records in both explanations. Define L = w(B−A). The observed passive signal in both cases is (1−w)A+wB. Even the unit coefficient is identical. The genuine source is A+L with no local addition. The alternative has source A and local addition L. This is coherent replacement of a share of one record by another. The task assumes these two possible explanations of previously established mixture evidence.

If p and q are the upstream and downstream signs, the response at one address and time j is

    y_j = p_j q_j U + q_j V + b + j d + e_j.

U and V are the upstream and local values. The post-switch offset b and drift d can be arbitrary at each address, constant and linear respectively over the experiment. Each error has magnitude at most 0.0001 except for one arbitrary replacement per address, possibly at different times. One further address can be unusable throughout. The signal, gains, normalization and injection must otherwise stay fixed. No clipping, switch transients or phase errors are modeled.

## What the Compass invented

| Objective | Command sequence | Upstream signs | Local signs | Scalar readings | Switch changes including reset |
| --- | --- | --- | --- | ---: | ---: |
| Detect a local contribution | 0 3 0 3 3 0 | + + + + + + | + − + − − + | 276 | 8 |
| Separate both contributions | 0 2 1 3 0 2 1 | + − − + + − − | + + − − + + − | 322 | 10 |

The four commands mean neither switch, downstream only, upstream only and both, in that order. The eight calibration values are additional. Counts exclude the cost of the earlier extraction and the original passive mixture detection. At the six-frame optimum, 50 of 1,024 sequences survive the fault requirement. At seven frames, 630 of 4,096 recover both channels. The direct alternating-flip control matches the six-frame noise margin and uses 12 switch changes including reset. The selective advantage here is four fewer changes in this model. The schedule can also be derived by hand.

The designer builds integer dependencies among the constant, time and unwanted pilot columns. Each dependence cancels those columns. It retains contrasts with nonzero response to the desired pilot. For example, the first three frames give y₀−2y₁+y₂ = 4V before errors. Other combinations protect against an arbitrary bad time. A single switch alone never suffices. With only the first, V is absorbed into the offset. With only the second, U and V have identical signs.

**Why six and seven are minimal for this task.** Two explanations can disagree about which reading went bad. Delete those two times. With five or fewer frames one local sign occurs at most twice, so the remaining local signal can look exactly constant. The unknown offset hides it. For joint recovery in six frames the two most frequent sign pairs occupy at least four frames. After two deletions those two types cannot separate two amplitudes from an offset. These obstructions apply even without ordinary noise. They concern per-address separation of arbitrary amplitudes under this fault model. A known catalogue or restrictions on the drift can change the question.

## What survives finite precision

For each pair of suspect times, maximize the absolute response of a surviving contrast divided by the sum of its absolute coefficients. Minimize that value over deletions to obtain the margin. A linear contrast with maximum normalized response can be supported on at most four times. Indeed maximize a linear objective over the nullspace intersected with the unit one-norm ball. At a nonzero optimum choose a vertex. On its occupied signs the norm is one more linear equation besides the at most three nuisance equations, so more than four nonzero entries would admit a two-sided perturbation. The designer enumerates the three- and four-point dependencies. Its [independent check](audit282.py) verifies surviving contrasts and explicit matching nuisance fits on the worst deletion for each winner.

The six-frame margin is 2/3. At each slot mark contrasts exceeding their error budget. A common bad time can explain all markings only if it touches all those contrasts. Reject zero local signal at that address if their supports have empty intersection and alarms exist. Under V = 0 at most one address can be rejected, the permanently damaged one. A real local amplitude strictly above 2ε/(2/3) = 0.0003 in magnitude survives any replacement at an otherwise functional address. Thus three such addresses suffice for two flags even after a whole address fails. The decision is positive for local injection when two or more addresses flag. Without the two-class promise, fewer flags mean unresolved.

| Minimum replacement share | Pairs guaranteed in both orders | Minimum qualifying addresses before one permanent fault |
| --- | ---: | ---: |
| 25% | 2,850/2,850 | 41 |
| 10% | 2,850/2,850 | 41 |
| 1% | 2,850/2,850 | 34 |

All 66 pairs within the twelve previously enclosed windows pass. The remaining windows inherit the conditional status in [280](STUDY280.md). The bound uses the distance between each pair of archived coefficient intervals. The smallest third-largest gap is 0.6743659985005586 at IDs 17 and 52. The resulting sufficient share is strictly above 0.04448623% after rounding up. This is an archive bound for **local replacement detection**, not a lower limit on finding two independent waves. In particular 281 did not certify every 1% mixture. This procedure also reacts to other fixed local additions.

The [replay](verify282.py) used interval midpoints at 1%, large deterministic drifts, endpoint errors, arbitrary replacements rotating across addresses and a further slot copied from the rival. The uniform guarantee comes from the interval and deletion proof. The replay illustrates it. The joint design has margin 4/5 on both channels. For each possible bad time intersect the surviving contrast intervals, then take the hull over possible times. Two feasible values differ by at most 2ε/(4/5), so a hull midpoint costs at most 0.000125 on any functioning slot. The check covered 13,984 scalar recoveries on 76 cyclic pairs in both scenarios. Passing that bound to 281's rank certificate preserves all 2,850 central mixture separations for upstream shares from 25% to 75% with one failed slot. This last step propagates bounds without replaying every joint waveform.

## The invariant and its limit

After canceling the known upstream sign in the ideal model, consider a single two-by-two area M of the response matrix. A genuine mixture retains the same area in both phases. For local replacement the two signed combinations are A + w(B−A) and A − w(B−A). The exterior-product identity from 281 gives

    M₊ =  w(1−w) K
    M₋ = −w(1+w) K
    w  = (M₊ + M₋) / (M₋ − M₊).

For any nonzero K the unknown geometry cancels. This follow-up is an exact algebraic observation with [four rational controls](audit282.json). The ratio assumes drift removal, known relative gains and two rank-one constituents. Small denominators can make the estimate unusable. No noisy share-estimation claim is made.

**The deeper boundary is whether the two locations can be made to respond differently.** If the injector adds p_j L instead of L, the record becomes p_j q_j(A+L) plus exactly the same disturbance. Every allowed command now agrees. Even adaptive commands give identical transcripts by induction. An upstream injection also inherits the source sign. A partly following fraction ρ leaves only (1−ρ)L in the distinguishable channel. The bound then applies to the product w(1−ρ). One needs an independently trusted access point to assign a cause beyond that ambiguity.

[Scores](score282.json) · [Exact audit](audit282.json) · [Chart code](plot282.py). In this directory with managed disk Scratch run `bash ../compass_cpu.sh SCRIPT --check` for `design282.py`, `verify282.py`, `audit282.py` and `plot282.py` in that order. The plotted figure uses Pillow and DejaVu Sans. The analytical bounds are paper arguments with exact numerical checks.

Carrier: catalytic_tape
Geometry: source and injection responses after removing nuisance drift and two suspect times
Tape-native loop: change phase signs, read the response and restore the switch state
Repro: bash ../compass_cpu.sh verify282.py --check
Hardware dependency: none
