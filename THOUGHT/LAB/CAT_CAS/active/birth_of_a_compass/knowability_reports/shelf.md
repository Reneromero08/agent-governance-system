# Two documents took four calls even with full knowledge of the index

FRAME: readout
OFF-FRAME: eight calls to a top-one document index accepting signed mixtures of returned vectors
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_shelf.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, does an observed direction give the next experiment new reach?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline document search under a restricted API, no throughput or semantic relevance claim

Research-Gate: diagnostic competitive and frequency stop for compass-counterfactual/069. Shortest paths and exact recompilation are separate post-score checks.

[Protocol](SHELF_TEST.md) · [Gate](../../../../_research/gates/compass-counterfactual/069.result.json) · [Weights](shelf.holo) · [Traces and witnesses](shelf_ledger.json) · [Pairs](shelf_pairs.json) · [Bound protocol](SHELF_BOUND.md) · [Checker](shelf_proof.py)

**STOP_LOCAL_TUNING.** The learned searcher reached two EIGEN_HOLO documents at the earliest possible time, even compared with a controller that knew the complete bank. The stronger practical result belongs to a simple alternative. It matched or exceeded the learned score on every search. The old [Thimble](thimble.md) rule could implement that alternative exactly once I supplied the equations.

## What changed at each call

A service returns a single document with maximum dot product. No exclusion list. A handle lets the user include that document's vector in later probes. Replaying a returned handle always retrieves itself. A searcher restricted to reissuing individual handles can reach just one relevant item. A searcher allowed to send signed combinations may find a second item that gives it the direction needed to reach a third. This capability is conditional on a deliberately restricted interface. An ordinary top-eight service settles the task in one call.

Both test banks use 192 actual Lab files, with 48 separate seed files each. The vectors encode hashed adjacent token pairs with a private orthogonal coordinate to equalize length. Relevance means membership among the seed's original top eight. It has no human semantic labels. EIGEN_HOLO supplied documents only. The learner is a small CPU PyTorch network.

I supplied the signed operation, the eight input features, a four-sweep shared network, differentiable ranking loss, full practice index and labels, optimizer and development selection. The learner started with zero output. It learned all 161 parameters of a shared coefficient rule without a prescribed sign. On the test banks **all 2,541 issued coefficients were negative**. It learned to move away from earlier documents. This observation alone does not identify a projection algorithm.

## Frozen results

| Distinct top-eight hits out of 384 | EIGEN_HOLO | FORMULA |
|---|---:|---:|
| Initial program | 48 | 48 |
| Selected learned program | 232 | 248 |
| First training round | 232 | 248 |
| Training on ideal histories | 258 | 211 |
| Strongest centroid | 246 | 304 |
| Orthogonal projection | 277 | 323 |
| Ridge, 0.05 | **279** | **324** |
| Searches with three certified links, at least eight required | 2 | 3 |

Ridge with 0.05 won 75 searches and tied 21. The prespecified eight-hit advantage failed on both banks. The learner repeated 38 and 15 results, versus eight and zero under ridge. Even eliminating every repeat in favor of a relevant document would leave deficits of nine and 61 hits if other answers stayed fixed. Novelty alone cannot explain the loss.

Development selected the first on-policy round at 231 hits. Every one of those 128 training histories contained only its first result repeated. The next rollout had 914 distinct results summed over seeds, but no descendant surpassed that development score. The ideal-history trainer peaked at 252 in round six. Rebuilding on-policy training without saved weights reproduced the logs and selected program. Recomputing dots by direct set intersections and ranking with integer arithmetic reproduced every live action and answer.

## Which discoveries were necessary?

Withhold the last handle from the actuator and retain its data. For the new target, take its dots with all remaining handles, including the seed. If this projected point is a convex combination of other points, every old linear probe gives it the corresponding average score. To win, all the contributors must tie. If any positive contributor has an earlier index, it wins instead. A single such witness rules out **all** real combinations of the earlier handles, including commands outside the deployed limits.

The [grader](audit_shelf.py) found candidate witnesses numerically. The [independent checker](shelf_proof.py) reconstructed the vectors from Git and verified 76 and 77 witnesses with exact fractions. The [Lean lemmas](Shelf.lean) check the weighted score argument. We give no credit for unresolved cases. Only adjacent first-time relevant answers qualify. The witnesses are sufficient, and their absence does not certify access.

| Length of longest certified run | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| EIGEN_HOLO | 1 | 22 | 23 | 2 |
| FORMULA | 0 | 34 | 11 | 3 |

### An alternate route can invalidate a depth claim

[After scoring](SHELF_BOUND.md), I froze a stronger check on all five triples. The service always takes the seed on call one. For every possible second answer we intersect the 192 ranking inequalities in the first coefficient. For every feasible new second answer we check whether call three can retrieve the target from call four. Every competitor j requires a score difference of at least one integer unit if j has higher priority, zero otherwise. Eliminate the second weight by multiplying every lower and upper pair by positive factors and adding to cancel it. Enforce the box and integer bounds. A surviving alternative requires a concrete pair of integer weights and a verified response.

| Family and zero-based seed | Actual bank indices | Possible new second answers | Minimum calls for last target | Shorter route |
|---|---|---:|---:|---|
| EIGEN_HOLO 32 | 108 → 176 → 145 → 6 | 4 | **4** | None |
| EIGEN_HOLO 38 | 51 → 55 → 142 → 128 | 4 | **4** | None |
| FORMULA 5 | 95 → 108 → 68 → 44 | 5 | 3 | 95 → 38 → 44 |
| FORMULA 33 | 174 → 126 → 18 → 168 | 3 | 3 | 174 → 143 → 168 |
| FORMULA 38 | 32 → 181 → 99 → 128 | 3 | 3 | 32 → 172 → 128 |

In the first example the seed was `task1_plv.py`. The controller received `task2_dispersion.py`, then `_catalytic_offload.py`, then `gpt2_generation.py`. It combined those three with the original seed using weights −0.128549, −0.112652 and −0.196544 to reach `r4_df_stability.py`. A different controller might find a different four-call route. No allowed route can do it in three. The target was identified retrospectively from the trace. This proves an access cost, without implying that the controller planned for that particular document.

### The existing rule already computes the winning commands

For received columns D, take G as their normalized Gram matrix and s as their normalized seed dots. The rival solves (G + 0.05 I)u = s and sends the seed minus Du. Its residual dots with observed documents are 0.05u before rounding. This explains how a familiar linear solve can become a retrieval query.

As an additional correctness check, rebuild Thimble's elimination program from its four original failed examples. Apply it to the same equations over exact rationals, check every solution by substitution, and enforce the service's millionth quantization. Both complete command and response digests match the original rival, covering 768 calls. I supplied the equations and chose the already-scored 0.05 rival. The Compass has yet to discover that translation independently. **This study earns no autonomous invention steps.**

## Resources and replay

One training run per learner, 16 rounds with eight full-batch updates each on 896 practice prefixes, 17 development passes of 384 calls per learner, 16 on-policy practice passes of 1,024 calls, and one complete on-policy reconstruction. The ideal trainer constructs its histories from practice rankings. The selected packets occupy 3,346 and 3,335 bytes as canonical JSON. Each of 21 scored arms made 384 calls per test family. Independent verification repeats the live actions. The simulated index evaluates every candidate. No throughput advantage is inferred.

The measurement used 9.76 process CPU seconds and 23.79 elapsed seconds, peak 441,836 KiB, excluding Git child CPU, imports and the separate proof. Replay used 8.85 CPU seconds and 16.45 elapsed seconds and reproduced the three artifacts byte for byte. Run the header command followed by `shelf_proof.py` under the same interpreter from this directory. The checked environment used PyTorch 2.13.0+cpu, NumPy 2.5.1 and SciPy 1.18.0. The revision named in the protocol and the earlier Draft and Thimble packets must be present.
