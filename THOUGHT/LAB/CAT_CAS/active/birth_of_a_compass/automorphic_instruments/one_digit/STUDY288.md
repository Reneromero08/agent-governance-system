# Study 288. Learning the geometry of unresolved possibilities

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures

Research-Gate: diagnostic finite catalogue, both panels below the registered minimum useful effect

**Eigenbuddy learned when the instrument would abstain.** Compass used those predictions to choose a different second measurement in 1,035 of 2,172 episodes compared with the restored reader. It identified the secondary uniquely in 559 episodes, versus 507 with restored weights. Its advantage over the strongest simple rule fell below our preregistered threshold in both panels. We stopped this training approach.

**The pattern of inconclusive readings itself distinguishes waves.** Across all six tests it separated 331 pairs of candidates that shared the same underlying sign code. Losing the signs merged 30 other pairs. Knowing where the sensor went quiet added about one bit per candidate in these catalogues relative to sign alone. The width of the archived intervals can carry identity. This is a property of the specified reader and the reused levels.

![Two examples of sign and abstention patterns with the cost of the second measurement](MASK288.png)

## What the learner gets to do

[Study 287](STUDY287.md) rewarded a single exclusion. Here the 99% primary is known. The 1% secondary is one of nine or ten possibilities. The reader sees the catalogue of single-level mean intervals, an opening test, its reported letter on the mystery mixture and the candidates compatible with that letter. The reader never receives the mystery's individual mean intervals, true index or unasked product readings. Its job is to split the **remaining** possibilities. The six actions are the variances at norms 5, 13 and 17 and their three pairwise covariances, in that order.

For each candidate and action, Eigenbuddy predicts whether the interval excludes zero. The supplied arithmetic rule determines the candidate sign from the contrast of the singleton midpoints. A probability below 0.5 predicts an inconclusive reply. Compass considers all other tests. If a test predicts groups of sizes n₁, n₂, … inside a surviving block B, its cost is

    ordered rival pairs = Σ nᵢ(nᵢ − 1)
    mean wrong rivals   = ordered rival pairs / |B|.

Each member of group i has exactly nᵢ − 1 indistinguishable alternatives. For a uniform hidden secondary, minimizing this count is equivalent to maximizing the order-two Rényi entropy of the predicted replies in B. The planner chooses one action for the entire block, breaking ties by index. Only measured letters remove candidates. Prediction errors can waste a test but cannot by themselves eliminate the true candidate.

The training objective was binary decisiveness. We supplied the sign rule, the six actions and this planner. Learning the pattern of abstentions lets the system estimate a partition. It did not discover the arithmetic or entropy formula from scratch.

## Frozen test

[Plan](../../../../../_research/gates/primon-invariant/002.plan.json) at `df5f257df`. Predictions, checkpoint, chooser and grading code at `c7fe265ac` before opening the test products. No new bands. Use both directions of every cross-group pair. Pairings on the test panels cross the two former Study 287 holdouts. The levels have been studied previously. Training and both panels share no level this round.

| Purpose | Groups | Directed mixtures | All six openers |
|---|---|---:|---:|
| Train | 0–18 and 19–37 | 722 | 4,332 training replies |
| Nine candidates | 38–46 and 57–65 | 162 | 972 episodes |
| Ten candidates | 47–56 and 66–75 | 200 | 1,200 episodes |

The [native reader](predict288.py) inherits [287](relay287.holo), updates core and head once per training reply in a seeded shuffled order and seals the [new weights](relay288.holo) separately. Eleven tensors changed. Restoring the 13,524-byte record reproduced all predictions. The initial weights were restored in memory and their file pin checked. No shared model was changed. Sham training uses the same inputs, parent and label counts with shuffled labels.

All arms use the same [interval instrument](instrument287.py), including 0.0001 of extra width on each side of every mixed coefficient. A positive or negative letter means the entire interval lies on that side of zero. The third letter means it includes zero. Two candidates match exactly when they give the same reported letter, including abstention. This is a deterministic simulation of a reporting rule. If the instrument could arbitrarily erase or substitute readings, these eliminations would need a different guarantee.

## How many rivals survived?

| Mean other candidates remaining | Nine | Ten |
|---|---:|---:|
| After the opening alone | 4.121 | 4.750 |
| Best fixed follow-up per opener in hindsight | 1.693 | 2.237 |
| Midpoint signs, restored weights or shuffled labels | 1.636 | 2.173 |
| Nominal interval margin | 1.549 | 1.993 |
| Isotonic calibration of that margin | 1.477 | 2.028 |
| Learned partition | **1.453** | **1.977** |
| Best common action per block in hindsight | 1.372 | 1.860 |

The nominal rule divides the predicted absolute covariance by the visible mean-product uncertainty toward zero plus nominal product padding. It predicts exclusion above one. The isotonic rule fits a monotone success curve to those same ratios on training data. It switches at about 1.61. Both restored and sham readers predict every test decisive, reducing exactly to midpoint signs.

Across all 534 first-reply blocks and the five possible follow-ups, the reader correctly classified 22,653/24,265 within-block pair comparisons as tied or separated (93.36%). The isotonic rule got 22,521 and signs alone got 18,534. These comparisons share candidates and repeat across openers. The trained reader predicted 464 of the 542 inconclusive replies and incorrectly predicted 23 further abstentions.

The primary outcome was mean wrong rivals. Gains over the strongest simple comparator were 24/972 = 0.02469 and 20/1,200 = 0.01667. Both miss 0.05. Restoring the weights cost 178 and 236 additional surviving rival incidences. No true candidate was lost. Reversing candidate order never changed the learned choice. [Paired costs](pairs288.json) and [decision](../../../../../_research/gates/primon-invariant/002.result.json) give STOP_LOCAL_TUNING. No second trial. This is a deterministic census of these cases at one seed.

## The invariant behind the third letter

Let A denote the known primary, S the six midpoint signs, M the six indicators of decisive readings, and T the actual ternary transcript with zero encoding an inconclusive answer. On all 2,172 held-out entries, T = M ⊙ S. There are no exact zero midpoint contrasts and no contradictions on a decisive sign. In this regime M is recoverable from T. Applying the chain rule in the two orders gives the exact accounting identity

    H(T | A) − H(S | A) = H(M | S,A) − H(S | T,A).

The first term on the right counts distinctions visible through the abstention pattern even when signs agree. The second counts signs lost to abstention. A sensor with a fixed mask contributes nothing to the first term. A mask determined by sign alone cannot split a sign class. Conversely, when all signs remain inferable, the second term vanishes. This compares two finite reports. Neither can create information beyond the underlying data available to the sensor.

| Six-test audit, uniform directed mixtures in each panel | Nine | Ten |
|---|---:|---:|
| Same-sign rivals distinguished by the mask | 162 | 169 |
| Different-sign rivals merged | 2 | 28 |
| Unordered rival pairs, same primary | 648 | 900 |
| Unique secondaries by signs alone | 18/162 | 20/200 |
| Unique secondaries by ternary transcript | 101/162 | 111/200 |
| Mask information given signs, bits | 1.169 | 1.017 |
| Sign loss given transcript, bits | 0.025 | 0.089 |
| Net change, bits | **+1.144** | **+0.928** |

These quantities use all six entries in hindsight. They are separate from the two-test acquisition score. Primary 38 with secondary 57 or 59 gives six positive signs. The variance at 5 is inconclusive only for 57. Conversely, with primary 49 both 66 and 67 yield six inconclusives despite two opposing signs. Such examples rule out either code uniformly refining the other.

### Why the lost information is bounded by connectivity

For a two-source mixture the covariance of the prime means has the rank-one form w(1−w) v vᵀ from [287](STUDY287.md). Write εᵢ for the sign of vᵢ. A decisive off-diagonal sign is εᵢ εⱼ. Around a cycle the product is +1 since each vertex appears twice. Three nonzero directions therefore allow four orientation codes after removing one global sign.

Connect i and j whenever their cross term is decisive. Given consistent labels, fix one sign per component and propagate along paths. The cycle condition makes this independent of the path. Flipping every sign in any component preserves all visible edges. These are all choices, so c connected components allow exactly 2^(c−1) relative orientations before catalogue restrictions. Consequently H(S | T,A) ≤ E[c−1] bits, here 0.235 and 0.355. The proof extends to any number of nonzero real contrasts in a rank-one model. Zero contrasts, inconsistent cycles and higher-rank mixtures require separate treatment.

[boundary288.py](boundary288.py) exhausts all eight edge masks and four orientation codes, checks the identity on the reports and audits all rival pairs. Of 362 transcripts, 277 had a connected graph. Every one of the 30 lost pair distinctions had a disconnected graph. Twenty-nine had no visible cross edge at all. Disconnection permits a merge. The remaining catalogue constraints can still prevent it.

## Connecting the Lab

The [common record](events288.json) stores one decision per information block. Erasing the second answer revives the candidates in the opening block outside the final cell. A substitute must preserve every separated pair simultaneously. Only 188 of 425 splitting blocks admit a different action with that property. This implements the [Compass substitution question](../../../../../_refactor/handoffs/COMPASS-20261222000922.md) at the decision point. The [chooser](blocks288.py) uses only predicted rows. The reusable [information calculation](boundary288.py) accepts arbitrary finite reports grouped by public context.

The largest remaining uncertainty is whether mask information travels with the physics or the instrument. Another reader with different uncertainty widths could assign different masks to the same waves. A future transfer test would need independently calibrated enclosures and fresh episodes. Keep the sign constraint fixed and test which distinctions survive a change of reader. No additional tuning or weight promotion here.

## Cost and replay

Training uses 114 singleton coefficients and 8,664 product coefficients, shared with the controls. A sham repeats the 4,332 updates. The prior checkpoint and archived inversion are existing assets. At decision time the catalogue uses 30 or 33 public singleton intervals. Two ternary replies are requested from the mystery. The catalogue supplies n opening replies plus one follow-up for each remaining candidate, at most 18 or 20 replies per episode. The ledger reports those caps. Summed without caching, catalogue calls total 13,726 and 18,900. Each simulated catalogue call uses two product coefficients with the public means cached logically. A mystery call uses three mixed means internally and two products. Only its letter is exposed. A second call can reuse the means. Each network policy scores six potential actions per candidate. No speed or hardware claim.

The replay precomputes 2,172 test letters for the full audit and hindsight arms. The sealed action routine gets only a predicted subtable and opening column index. It cannot consult those grades. The [direct audit](audit288.py) independently enumerates every hidden secondary and follow-up on the same sealed data. It reproduces choices and rival counts. The [verifier](verify288.py) also checks the letters against an independent rational implementation. The [forecast tape](sealed288.json), [examples](audit288.json) and [information ledger](boundary288.json) are committed alongside the code.

With repository Python, PyTorch 2.13.0+cpu and managed disk scratch, run `bash ../compass_cpu.sh SCRIPT --check` from here for predict288.py, verify288.py, audit288.py, boundary288.py and plot288.py in that order.

Carrier: catalytic_tape
Geometry: intersections of ternary reply partitions
Tape-native loop: predict an unresolved block, query, verify and restore the parent reader
Repro: bash ../compass_cpu.sh verify288.py --check
Hardware dependency: none
