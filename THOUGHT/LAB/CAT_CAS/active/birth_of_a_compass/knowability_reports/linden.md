# Linden · What one weight update hides about another

FRAME: readout
OFF-FRAME: counterfactual prefix training snapshots on isolated Eigen Buddy V2 adapters
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error linden_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a measuring program from partial predictions of actual weight changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: training telemetry in software, no deployed edits or language quality claim

Research-Gate: diagnostic negative transfer for compass-counterfactual/082. STOP_LOCAL_TUNING.

**Compass inferred a working sensor from two small training histories. It never acquired a new type of access.** The receiver already had permission to choose arbitrary left and right vectors. It learned which vectors to use together, and their answers influenced later questions. The analytic controller recovered every update more cheaply. No additional level of autonomous invention is established.

[Precommit](LINDEN_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/082.plan.json) · [Rule](linden.holo) · [Pairs](linden_pairs.json) · [Verdict evidence](../../../../_research/gates/compass-counterfactual/082.result.json)

## The test

On a private copy of [Eigen Buddy V2](../../../../EIGEN_HOLO/eigen_buddy/core/forward_adapter_v2.py), take a real training step on each successively longer prefix, returning to the same weights each time. Tell the receiver the change V in the value projection. Withhold the change Q in the query projection. It can ask the sender for complex numbers of the form l* Q r. Each reconstruction becomes its own history. Prefixes are counterfactual branches, not a continuous training trajectory. The sender can see Q. We priced communication from sender to receiver, excluding the reverse messages that specify probes. No speed, loss improvement, or model deployment claim follows.

The [learner](linden.py) selected a temporal filter from nine, then searched 13 × 13 pairs of singular directions or constants and 16 coefficient models per pair. I chose this grammar, rank objective, basis expansion by batch width, verification probes and fallback order. I derived the source-informed baseline separately. The selected rule was frozen at 14e64004c before transfer. On two width-one, eight-channel histories it selected

- F(X,t) = t X[t] − (t−1) X[t−1], with zero prehistory.
- Predict W = F(Q,t) from 0.555554653829762 F(V,t) / t. The adapter gives 5/9 for the coefficient. Thimble refit differed from the least-squares estimate by 3.33 × 10⁻¹⁶.
- Measure the missing part using left directions of the current U = F(V,t) and right directions of the preceding reconstructed W. At t > 1 read their b × b intersection, then validate with two independent scalar checks.

## What survived

Each bank has six fresh installations, two layers represented, b from 2 to 4, seven prefixes and 32 × 32 complex matrices. Each entry below gives hits out of 42, query readings and net score. The score counts saved entries on hits, floored at zero per prefix, less 1,280 development entries per bank for Compass. Each arm also receives 43,008 value entries per bank. Full [records](linden_test.json) and [transcripts](linden_calls.jsonl) are retained.

| Controller | Multi | Rollout |
|---|---:|---:|
| Compass | 42 / 5,486 / 36,252 | 42 / 7,528 / 34,214 |
| Source equation, same fallback | 42 / 5,486 / 37,532 | 42 / 7,528 / 35,494 |
| Source equation, preserve right directions | 42 / 942 / 42,066 | 42 / 1,064 / 41,944 |
| Source equation, no checks | 34 / 348 / 34,575 | 31 / 348 / 31,501 |
| Source equation, left strip | 34 / 4,032 / 31,712 | 31 / 4,032 / 28,768 |
| Random frame | 42 / 36,948 / 6,132 | 42 / 36,948 / 6,132 |
| Persistence | 0 / 0 / 0 | 0 / 0 / 0 |
| Full | 42 / 43,008 / 0 | 42 / 43,008 / 0 |
| Generic low rank | 42 / 24,136 / 18,872 | 42 / 24,136 / 18,872 |

Worst relative Frobenius errors were 0.0000771 and 0.0001003 against 0.005. Of 30 eligible prefixes per bank (t ≥ 3), 25 and 23 passed without extension and failed both interventions. One subtracts the contribution of the current block while preserving all previous evidence and checks. The other retains the forecast, reverses predecessor order for constructing the new probes, and pays for fresh answers. No cyclic answer shuffle recovered any of these 48. Each bank used another 290 offline counterfactual readings. This tests a particular reconstruction. An alternative decoder could reuse the validation values differently. A cold compiler recreated the program, and the receiver replayed every answer without access to truth. The source controller independently reconstructs the same sensor.

**The competitive design had insufficient headroom.** Even perfect free query reads leave a ceiling of 43,008 − 1,280 = 41,728. The measured comparator exceeded that by 338 and 216 before requiring the 1,024 margin. Even waiving induction would leave just 942 and 1,064 possible improvement. These are bounds given the observed rival, discovered after scoring. The registered criterion stands. Total charged complex readings were 49,774 vs 43,950 and 51,816 vs 44,072. Acquisition took 13.38 CPU seconds, induction about 0.43 and full replay 13.81 on this host. Audit copies, local compute and rollback are real costs outside the score.

## Why the expensive failures all went the same way

This explanation uses the archived outcomes after scoring. No fitted rule or additional run. In exact causal arithmetic let Z collect the b current layer inputs as columns, P their prefix means, and E the local feedback errors before division by batch size and prefix length. Write s = −0.45 lr / b. The [adapter](../../../../EIGEN_HOLO/eigen_buddy/core/forward_adapter_v2.py#L140) uses a common error for both products. Earlier terms cancel when differencing because the prefixes share weights and the computation is causal.

    U = s E Z*                   W = (5/9) s E P*
    D = W − (5/9t) U = (5/9) s ((t−1)/t) E Pprev*

When Z and Eprev have full column rank, D fits inside the current U column space and preceding W row space. With exact history their b × b intersection suffices. With equal inputs z,z the errors u+v,u−v contribute only 2u z* to the visible product. D still contains v times the difference between the two old contexts. A measurement confined to the current column space can miss that entire contrast. Conversely, equal previous errors can hide a context contrast from the previous row space. Neither side is universally safe.

On all 12 expensive prefixes, layer zero had a repeated token at the same position. Four other layer-zero repetitions and 20 layer-one repetitions needed no extension. A repeat alone is insufficient. Using the exact saved snapshots to diagnose D, projecting onto the leading b current left directions lost between 2.43% and 51.15% of its norm (median 19.41%). The leading b previous right directions lost at most 0.00138%. This diagnostic uses true history only after scoring. The controller saw reconstructed history.

My fixed fallback widened the right side while keeping the deficient left side. Every one of those 12 extensions required completion to a full matrix. Keeping the right side and widening the left used one strip and passed every check. The difference is exactly 32(32−b) readings each, totaling 4,544 and 6,464. That explains the entire query cost gap. The matched source equation made the same expensive choices. Swapping a hard-coded branch now would just copy the winner.

## What can be certified independently of a search

For an ideal factor model, hold all past data and a full rank Pprev fixed, with t > 1 and s nonzero. Permit unconstrained complex current factors consistent with U. Let a = rank(U), and factor U/s = L B with L of size d × a and B of size a × d, both rank a. Consider

    E = [L C | H]              Z* = [ C⁻¹ B ]
                                     [   0   ]

C ranges over invertible a × a matrices and H over arbitrary d × (b−a) matrices with E full rank. All these possibilities give the same U. D varies injectively and linearly in C,H because Pprev has full column rank. Along any fixed adaptive transcript fewer than a² + d(b−a) complex linear queries have a common nonzero kernel on these parameters. Perturb along that kernel by a sufficiently small amount to preserve both rank conditions. The first answer remains identical, hence the next query remains identical, inductively through the last one. Two different D survive. This proves a worst-case lower bound for deterministic exact recovery, even with past evidence and recomputation.

At a = b this matches the b² block when Eprev is also full rank. At a = b−1 the bound jumps to (b−1)² + d. With d = 32 and b = 4 that is 41 instead of 16. The larger family permits arbitrary factors, including after changes of latent basis. The argument supplies no such alternative native token streams, no approximate lower bound and no claim that this rank defect always costs a full strip. [Seven Lean lemmas](Linden.lean) verify scalar rational identities used in the explanation. The matrix dimension argument above is by hand. [FormalGen and ledger checker](linden_proof.py) verifies the locked statements, a rejected mutation, sealed records, token counts, projections and cost ceiling.

## Reproduction and next decision

Run REPRO here for the independent checks. Substitute `audit_linden.py check` for `linden_proof.py` for the [native deterministic replay](audit_linden.py). The replay matched the learned artifact, all 12 transcripts and both score files byte for byte.

Stop this mechanism. A future claim of new access needs a pair of reachable states indistinguishable under **every** old experiment, a learner-created operation that separates them, and a subsequent experiment that requires its result. The discriminating operation must survive comparison to recompiling from the full transcript. Before spending a new gate, bound the maximum possible gain against the strongest shortcut and explicitly count who supplied each operation.
