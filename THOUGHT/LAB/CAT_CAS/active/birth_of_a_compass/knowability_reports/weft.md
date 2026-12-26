# Catalytic Scientist XII · Two weight updates from paid return attempts

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash weft.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only

Research-Gate: diagnostic negative result for compass-counterfactual/096. STOP_LOCAL_TUNING.

**The second update helped on all eight senders. The adaptive schedule did not earn its cost.** On 8,192 previously unopened tapes, the uncorrected receiver recovered 5,018 exactly, the first update recovered 7,071, and the second recovered 7,385. Across the entire job, including every attempt made to learn, using the first correction to decide which tapes to investigate finished three returns behind ignoring that correction in the ranking.

[Protocol](WEFT_TEST.md) and [gate plan](../../../../_research/gates/compass-counterfactual/096.plan.json) committed before implementation at `79b85c30e` · [Result](../../../../_research/gates/compass-counterfactual/096.result.json) · [Gate](weft_gate.json) · [V5 programs](weft.holo) · [Records](weft_records.json) · [Independent audit](weft_audit.json)

## One crossing on a tape the learner never saw

Look at **Euler capture 221096, row 1555**. This row was sealed away until both weight updates had been remounted. The audit then ran each local model on the sender's original trajectory. A single scalar at shear 13, column 5 separated the following predictions. Indices start at zero.

| Model on the same incoming half | Before rounding, in ticks | Integer update |
|---|---:|---:|
| Original sender, judge only | 102939.498110 | 102939 |
| Rounded receiver C | 102939.504537 | 102940 |
| First weight update | 102939.500614 | 102940 |
| Two updates with blind ranking | 102939.500777 | 102940 |
| Same selected rows, canonical second questions | 102939.500614 | 102940 |
| **Two adaptive updates** | **102939.499688** | **102939** |

The first model got closer, yet the return was still wrong. The second crossed the boundary by 0.000312 tick. In reverse, this fixed three original tape coordinates, 5, 8 and 10. Their correct values were −933252, 365049 and 94227. The always-update control also recovered this row. The other eleven alternatives missed it. These pre-round numbers come from the [post-score diagnostic](weft_diagnose.py), never from training. Only the full sender check could authorize a return.

This is a practical distinction for the geometry of knowability. The coefficients of a sender can remain uncertain long after an observer has learned enough to make a specific decision. In this capture the second correction still left about 91% of the original distance to the parameters, measured in units of the local FP32 rounding radius. The disposition of that small correction relative to a rounding boundary mattered.

## What changed since 095

[The previous experiment](chisel.md) found six cases where the same three replies and projected model allowed two different originals. Those witnesses used one row at a time. Here every batch of 2,560 tapes shares a single unknown native EigenBuddy V4 sender A. A useful estimate of its weight error can transfer across rows with different conditioning. This is a different information source. The six old examples were not reused.

Each tape gives the recipient a public conditioning sequence, an endpoint X and the promoted CatOS V5 parameters. It can ask the sender exactly once. If the proposed original q is wrong, it still learns the pair

\[
Y=A(q),\quad Y\ne X,\quad A^{-1}(Y)=q.
\]

No hidden true original for X is supplied to the learner. Every training pair costs one of the attempts that could have earned a return. For a model with a left inverse, equality of the whole forward endpoint implies equality of the original. [FormalGen checked the Lean implications](Weft.lean), including the lesson from a rejection, separation and rollback. It gives no guarantee that the estimated weights are true or the inferred labels correct.

1. **Learn.** Start at C, the lifted FP32 parameters with native deterministic buffers. Attempt 512 actual returns. Use the measured pairs to fit a single weight correction. Test it on the last 128 pairs held back from fitting. Require a strict improvement in exact replay of their observed replies. If accepted, refit on the whole 512.
2. **Choose and ask.** Among 1,024 open endpoints, select 256 whose uncertain rounding decisions overlap those of other tapes. Propose originals using the first updated inverse. Validate a second update on the last 64 dispatches and refit using the 768 paid pairs if accepted. Store the chosen edits through CAT_CHAT and the V5 archive, then read them back. These models were used after transfer.
3. **Transfer.** Spend the remaining calls on the 768 deferred rows and 1,024 previously unseen rows. The latter form the common holdout for every method. Nothing learned from the replies in this wave goes back into the model.

All sixteen candidate updates passed their local validation tests. The version that always applies the new fit therefore tied exactly. The validation rule showed no added benefit on this candidate. A validation pass applies to the provisional fit. The refit itself is tested by subsequent returns.

## The controller's inference

At each measured pair, the receiver compares its own forward path from q with its inverse path from Y. Agreement supplies approximate negative labels at exposed thresholds. On a mismatch, a single signed tick separating the paths at the same cut suggests a crossing. A missed or cancelling second change can mislead this rule. The receiver checks only the eight nearest scalar thresholds per row, ignoring zero gradients and normalized margins above 2.5. It used 1,220 positive and 6,145 negative labels in the first wave, then 1,027 positive and 2,676 negative labels in the second.

For site i, gᵢ is the oriented, normalized gradient of a pre-round scalar with respect to the trainable parameters, scaled by the available sub-FP32 radius. The normalized distance to the threshold is tᵢ. With yᵢ equal to +1 for a proposed crossing and −1 for staying put, the supplied fitting rule minimizes

\[
\tfrac12\lVert m\rVert^2-\sum_i \log\Phi\!\left(4y_i(g_i^\top m-t_i)\right),\qquad |m_j|\le\sqrt3.
\]

Each update is a local weight vector within the same FP32 projection. Each receiver reconstitutes those weights from a signed 16-bit edit per free parameter and the canonical model. For scheduling, the controller computes pᵢ = Φ(gᵢᵀm − tᵢ), vᵢ = pᵢ(1−pᵢ). It selects rows with greatest

\[
 S(r)=\sum_{i\in r}\sum_{j\notin r}v_i v_j(g_i^\top g_j)^2.
\]

This treats two sites as mutually informative when a parameter movement affects both. The implementation forms a weighted second moment once and subtracts each row's own contribution. It checks that subtraction against direct pair sums. The score is a proxy for information, with no calibration claim.

**What the Compass did.** It inferred the sites and corrections from its replies, chose its second set of tapes, proposed new originals, tested both updates, and executed its remounted programs. Of 2,048 second-wave questions, 1,342 differed from the original C proposal. The learned ranking exchanged 601 of the 2,048 selected rows relative to blind ranking.

**What was supplied.** The architecture, local gradient observable, labeling heuristic, likelihood, scheduling score, validation test, refit, wave sizes and objectives were engineered for this test. The weights are local to each sender. New senders start from their own C. There is no demonstrated transfer of fitted weights between senders, autonomous invention of the scheduler, or deployed model change.

## What the paired tests say

| Fresh tapes, 1,024 per capture | C | First update frozen | Second update | Gain over first | Dependent |
|---|---:|---:|---:|---:|---:|
| Euler 219096 | 648 | 857 | 919 | +62 | 6 |
| Euler 220096 | 633 | 853 | 889 | +36 | 1 |
| Euler 221096 | 631 | 849 | 904 | +55 | 20 |
| Euler 222096 | 630 | 861 | 894 | +33 | 4 |
| Analytic 223096 | 636 | 920 | 945 | +25 | 5 |
| Analytic 224096 | 574 | 911 | 941 | +30 | 2 |
| Analytic 225096 | 579 | 882 | 928 | +46 | 12 |
| Analytic 226096 | 687 | 938 | 965 | +27 | 6 |
| **Total** | **5,018** | **7,071** | **7,385** | **+314** | **56** |
| **Fraction of 8,192** | **61.25%** | **86.32%** | **90.15%** | **+3.83 points** | |

The second update corrected 491 first-update misses and lost 177 previous successes. The net gain occurred in every capture. Exact recovery improved despite remaining weight error. On all eight captures both edits reduced the post-score distance to the original parameters. No wrong return was accepted.

The registered dependency test counts a fresh success missed by C, the frozen first correction, the blind schedule and the control proposing C on exactly the chosen rows. It also requires two accepted updates, a change in selected membership and at least one changed proposal. That gave 31 Euler and 25 analytic cases. This tests dependence on the specified alternatives, with no claim about the necessity of any single earlier reply. Reversing the comparison after scoring finds **51** successes for the blind schedule missed by adaptive, frozen, C and canonical second questions. Counting one direction alone overstates the advantage.

| Policy | Euler all / 10,240 | Analytic all / 10,240 | Combined all / 20,480 | Fresh / 8,192 |
|---|---:|---:|---:|---:|
| **Adaptive** | **8,460** | **8,655** | **17,115** | **7,385** |
| Always accept updates | 8,460 | 8,655 | 17,115 | 7,385 |
| Blind ranking using C only for selection | 8,449 | 8,669 | 17,118 | 7,361 |
| Highest uncertainty first | 8,455 | 8,632 | 17,087 | 7,365 |
| Fixed index order | 8,353 | 8,609 | 16,962 | 7,237 |
| Freeze after first fit | 8,181 | 8,487 | 16,668 | 7,071 |
| Lowest uncertainty first | 8,181 | 8,487 | 16,668 | 7,071 |
| Propose C on selected second rows | 7,896 | 8,158 | 16,054 | 7,278 |
| Pooled ridge, active | 7,242 | 7,132 | 14,374 | 5,999 |
| Pooled ridge, fixed | 7,153 | 6,998 | 14,151 | 5,832 |
| Remove positive labels | 6,840 | 6,885 | 13,725 | 5,666 |
| Canonical throughout | 6,401 | 6,084 | 12,485 | 5,018 |
| Shuffle labels within margin groups | 6,373 | 5,990 | 12,363 | 4,975 |

Both families met the terminal and dependency requirements. The required external margin over the best alternative was +16 per family. Observed margins were **0 and −14**. The intervention floor was 8, with scores 11 and 0. The official comparison takes the strongest alternative *separately* in each family. The three-return loss is the combined comparison with one specific control.

## What did it cost to learn those 24 extra answers?

The blind schedule still learns and uses its learned inverse for the paid proposals. It sets the estimated weight displacement to zero only in the choice of which rows to ask first. Its all-wave total was 17,118. The following post-score decomposition partitions the identical tapes, avoiding a comparison of dissimilar second-wave cohorts.

| Same row under the two schedules | Rows | Adaptive minus blind |
|---|---:|---:|
| Initial learning batch | 4,096 | 0 |
| Both asked early | 1,447 | 0 |
| Only adaptive asked early | 601 | −25 |
| Only blind asked early | 601 | +2 |
| Both deferred | 5,543 | −4 |
| Fresh after both models froze | 8,192 | +24 |
| **Whole job** | **20,480** | **−3** |

The 601 rows brought forward by the adaptive policy yielded 447 returns versus 472 when the blind policy delayed them. Even a good teacher can be expensive to ask before learning from the rest. The exact identity here is **whole-job advantage = fresh advantage + net change on the learning pool**. Those rows differ in both dispatch time and which evidence each model saw. The paired accounting cannot isolate timing as the sole cause.

The next research question is whether a controller can infer **which decisions can wait**. It would need to learn both what a proposed experiment teaches the remaining jobs and what the experiment itself sacrifices by going first. A useful falsifier would vary the remaining workload and the ability to postpone real work, with a simple scheduling policy and a costed retry as alternatives. New mechanism and new cases required. Do not tune these scores or reuse these captures for selection.

## Cost and verification

This was one finite trial on untrained CPU software models. Each panel contains four independent random senders. Rows from one sender share its weights. Euler used half-width 7 with ten steps, analytic half-width 6 with six steps. Each method used exactly 20,480 forward rows, one per tape. Identical batches were shared across alternatives. The complete trial executed 95,744 Euler and 99,328 analytic paid forward rows physically, plus judge-side source generation, original undo and one-tick corruption checks. If the authoritative generation remains available, use its native inverse.

Each method paid 5,242,880 query bytes and 2,129,920 reply bytes. Two update transmissions per sender used 160 Euler and 40 analytic frames in total per method, another 51,200 bytes including padding. The adaptive policy used 32 fits. The archive was 919,616 bytes and records 1,204,724 bytes. The [cost receipt](weft_cost.json) measures the complete scoring harness including controls at 60.43 seconds wall, 45.55 seconds CPU, 586.47 MiB peak. Deterministic replay took 87.84 seconds wall. The comparison matches query count and resource ceilings. Per-method CPU and energy were not matched or separately timed. No claim about equal compute efficiency follows.

The [ledger](weft_ledger.json) seals the controller and inputs. The [solver](weft.py) receives observed trajectories and local weights. The [service](weft_lab.py) seals questions before answers, validates dispatch, remounts programs and checks exact equality. The [runner](weft_run.py) checks the one-trial rule and frozen results. The [independent auditor](audit_weft.py) decodes frames, reconstructs weights from the promoted state, checks integer trajectories, every admission and rejection, the exact dependency counts and gate. Learning and ranking are covered by deterministic replay. The separate audit does not refit the solver.

From this directory run

```bash
bash weft.sh replay
bash audit_weft.sh
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B weft_diagnose.py
```

The last command prints the paired scheduling comparison and the single crossing above. None of these commands draws another sender or promotes a live model.
