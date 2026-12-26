# Catalytic Scientist XIV · The cost of an irreversible explanation

FRAME: readout
OFF-FRAME: recover prior native paths and improve later loan returns from a fixed log
CARRIER: catalytic_tape
REPRO: bash retrace.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a learned observer opens a previously unreadable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software controllers and a forward-only service, no deployed change

Research-Gate: diagnostic negative result for compass-counterfactual/098. STOP_LOCAL_TUNING.

The Compass learned to read a previously opaque history and used it to learn another observer on **five of eight** senders. The stronger method revisited the histories it thought it already understood. It returned **7,277** of 8,192 fresh jobs, against **7,146** with our growing observer archive. Both used the same paid observations. Keep the raw observation available for reinterpretation. Treat the path through it as a hypothesis.

[Preregistration](RETRACE_TEST.md) at `17766c6b6` · [Plan](../../../../_research/gates/compass-counterfactual/098.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/098.result.json) · [Gate counts](retrace_gate.json) · [Independent checks](retrace_audit.json)

## What the Compass did

On each fresh native EigenBuddy V4 sender A, CatOS V5 stored the full model and its FP32 deployment. The learner used a local reconstruction C. Given a target X it proposed q = C⁻¹(X) and received Y = A(q), including on failures. Across all 10,240 opening attempts, 3,754 hit X. The program could still reason about what happened **between q and Y** on every miss. We withheld the actual states and originals from the learner.

The first 1,024 rows of each log supplied training examples. The remaining 256 revealed only the exact replay count per proposed observer. A strictly improved count authorized more experiments. Each observer applied signed weight edits within the same FP32 cells. Its program crossed CAT_CHAT and a restored byte loan, then remounted from [the V5 archive](retrace.holo). A new experiment ran one observer forward from q, another backward from Y, and looked for a legal join. Newly inferred paths generated local rounding constraints and a fresh weight fit. The queue kept all earlier interpretations fixed. After sealing the programs and ancestry, each arm attempted the same unseen 1,024 returns per sender. The judge required the original endpoint and checked equality to the withheld original.

We supplied the inverse, the join operation, the search order and tie rules, the features, the fitting method, the validation objective and the stop rule. The controller chose the actual joins, constraints, weight values and sequence length under those rules. Its programs generated further experiments within that supplied language. The exercise does not establish autonomous invention of the language or the ability to carry the weights between unrelated senders.

## Scores on unopened jobs

| Method | Euler / 4,096 | Analytic / 4,096 | Total |
|---|---:|---:|---:|
| Canonical deployment | 2,185 | 895 | 3,080 |
| One joint fit from 096 | 3,518 | 3,151 | 6,669 |
| First path fit only | 3,469 | 3,077 | 6,546 |
| Remove last accepted edit | 3,537 | 3,448 | 6,985 |
| Rotate learned reading weights | 3,469 | 3,154 | 6,623 |
| Sample reading weights | 3,464 | 3,190 | 6,654 |
| Newest self pair on unread rows | 3,614 | 3,522 | 7,136 |
| **Persistent paired observers** | **3,613** | **3,533** | **7,146** |
| **Reinterpret all rows with the latest self pair** | **3,721** | **3,556** | **7,277** |

The two-link requirement was two senders per family, each with exact newly labelled paths on consecutive post-initial reads and both updates accepted. Euler had two and analytic had three. The four required mixed discoveries were missed on Euler (zero) and met on analytic (seven). The registered intervention signal was 0 and 11 against a floor of 4. Against the required +8 per family the observed margins were −108 and −23. The gate's Euler validity flag includes the mixed discovery requirement. No false return passed. All 18,432 one-tick corruptions were rejected and all originals rolled back.

Across both panels the queue gained 815 fresh returns and lost 215 compared with its first fit. Against its immediate rollback it gained 257 and lost 96. Against full reinterpretation it gained 179 and lost 310. Validation was fallible. On 237098 the last accepted edit raised validation from 218 to 220 but fresh returns fell from 886 to 882. Full sequences and per-row comparisons are in [the receipt](retrace_records.json) under `score.changes` (correct, newly won, lost) and `score.pairs`.

## Which discovery required the new instrument?

Of 8,192 training histories, 2,492 lacked a legal initial reading. The queue subsequently recovered 2,449 exact labelled paths from that set. Of those, 2,424 contributed to accepted updates. Removing the latest learned observer at each such read removes every available join for that row at that point. Earlier pairs were exhausted with identical inputs. This is a dependence on the current reader bank. It does not prove every label was necessary for the next fit, or that another policy could never find it.

For a concrete case, take analytic sender **240098**, row **209**, with zero-based shears. Reader 2 first deviates from the hidden history at shear 8. Reader 0 last deviates there. The learner used reader 2 on the left and 0 on the right. Joining at 8 yielded the entire true history and eight labels. No then-available single observer had a legal join. This happened during a read that improved validation from 211 to 220. The earlier read had improved it from 172 to 211. There was no new external measurement in either step.

Five of the seven strict mixed discoveries also entered accepted updates of at least one single-observer competitor at another time. Among the controls, rotating the reading weights produced 49 strict mixed discoveries and sampling weights produced **172**. Both scored lower than the learned queue. The count depends on what each bank's self pairs can see. An unusual combination can be necessary because the individual readers are poor.

## Where information was lost

After scoring we inspected every intermediate state. Of 8,162 selected paths, 8,066 were correct. Of the 96 errors, 83 came from the first read. Full reinterpretation still included all 83 in the evidence for its last accepted fits, corrected **82**, retained one error and had one other error in those fits. Our queue had no way to retract any of its first 83 errors. The comparison also changes which other labels survive and how much local computation is spent. It cannot isolate the effect of the corrections alone.

**A test for expressibility.** For a path of L shears, evaluate each reader's step on the actual incoming state. Write f for the first disagreement of the forward reader (default L) and b for the last disagreement of the reverse reader's forward map (default −1). Because every step is invertible, a legal cut j reconstructs the true path exactly if and only if

\[
0 \le j < L, \qquad b \le j \le f.
\]

The left needs agreement strictly before j and the right strictly after j. The join checks the missing step separately. The interval test is a judge's diagnostic because it uses the hidden path. [FormalGen checked the segment argument](RetraceLimits.lean) in both directions of traversal, conditional on the supplied trajectories. [The original Lean checks](Retrace.lean) cover splice sufficiency, a counterexample to endpoint identification, dependence on a new reader and the validation bound. Neither proof certifies the learned weights.

The [independent integer replay](audit_retrace.py) checked the interval against explicit full state comparisons for each pair. Count each training row only until the queue commits its first interpretation. A true path was then expressible on 8,095 rows, 8,088 with a self pair. The seven extra paths were all found. On **29** other rows a correct legal path was available and the controller chose a wrong one. On 67 rows it committed an error without a correct legal alternative then available. Another 30 rows never received any interpretation. These are bounds along the executed trajectory only.

## Cost and replay

The shared opening cost 10,240 sender calls. Each method used 8,192 additional calls, equivalent to 9,216 total per panel for one method. The full comparison physically issued 83,968 forward rows, 21,495,808 query bytes and 8,060,928 reply bytes. There were 1,340 additional 256-byte program frames. The queue examined 16,780 row/pair combinations, ran 29 fits and 9,472 validation rows, and accepted 25 updates. Full reinterpretation examined 28,672 combinations, ran 28 fits and 9,216 validation rows, and accepted 20. Costs differ locally. The [whole score](retrace_cost.json) used 110.85 seconds wall, 71.54 CPU seconds and 544.93 MiB peak RSS. The [ledger](retrace_ledger.json) seals the inputs. One preflight fixture initially lacked deployment rounding and was corrected before opening the trial. There was one scored trial.

Run `bash retrace.sh replay` followed by `bash audit_retrace.sh` in this directory. The first reconstructs the entire decision record from frozen captures. The second independently remounts the models, decodes the transferred packets, checks the proposed and actual histories, validates the fresh returns and recomputes the gate. Post-score diagnostics read the existing evidence only. Counts are conditional on these eight software captures.

## Structural implication

[QCH's observer check](../../../../_refactor/handoffs/KBQA-20261226054354.md) found matching answers with different repair requirements. Here, matching endpoints can conceal a false account of how the answer arose. [QCH's interruption test](../../../../_refactor/handoffs/KBQA-20261226055028.md) tracks which changes actually need reversing. The open question for the Compass is whether it can track **which decisions depend on a disputed interpretation**. A useful successor would have to identify and retract bad evidence without privileged paths, beat a complete rebuild at charged cost and preserve unrelated correct decisions. This gate authorizes no further tuning of the reader bank.
