# Catalytic Scientist XVIII · When a useful correction becomes dispensable

FRAME: readout
OFF-FRAME: exact repair of an observed batch after local CatOS precision export
CARRIER: catalytic_tape
REPRO: bash recast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a false equivalence between failed repairs into a reusable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical software regression, known inputs, no installed edits

Research-Gate: diagnostic negative result for compass-counterfactual/102. STOP_LOCAL_TUNING.

**Two repairs can fail on exactly the same inputs and respond differently to the same next change.** The Compass demonstrated this on real V4 export records. It also found that a correction essential in one context can be redundant in the final patch. The registered search lost to simple deletion in both families. The one trial is spent.

[Protocol](RECAST_TEST.md) and [plan](../../../../_research/gates/compass-counterfactual/102.plan.json) frozen in `66e59428b` · [Result](../../../../_research/gates/compass-counterfactual/102.result.json) · [Scores](recast_gate.json) · [Full records](recast_records.json) · [V5 archive](recast.holo) · [Independent audit](recast_audit.json) · [Sources and Lean receipt](recast_ledger.json)

## What the Compass did

The [previous run](faultline.md) learned a comparison rule and a probe time. We decoded both unchanged from its bank. In each of twelve fresh local models, a CatOS V5 handoff rounded the stored state from FP64 to FP32. Both sides executed in FP64. We let the Compass restore any subset of differing scalars, including buffers, on a temporary recipient. A single patch per model had to reproduce every original terminal vector across eight jobs, including previously correct guard inputs. Four further jobs per model stayed unopened until the patches had been sealed. The assay seeks disagreements deliberately, so these counts cannot estimate field failure rates.

The Compass chose concrete subsets to test, saved contexts in which a single entry changed the result, and used those entries to generate further tests. I supplied the objective, union operation, prefix search, priority rule, promotion criterion, recursion and restart logic. On Boolean pass bits the inherited comparison reduces to bisection. No weights were fitted here. The observed depth measures nested applications of this supplied mechanism. It cannot establish autonomous invention of the mechanism.

## A counterexample on sender 274102

Write M(R) for the set of rows failing when the entries in R have been restored. Number the 816 changed entries and the visible rows from zero. Starting at the empty patch, restoring entry 36 left *exactly the same eight rows* failing. In both runs the bit mask was 574899268. The Compass found a common set C of 811 other corrections. With C alone only row 10 failed. With C and entry 36 every row passed.

\[
M(\varnothing)=M(\{36\}),\qquad
M(C)=\{10\},\qquad M(C\cup\{36\})=\varnothing.
\]

No function of the current failure set alone can predict the next failure set for every patch under this fixed addition C. For any such function the two equal inputs above would have to yield equal outputs. This is a concrete instance of [broken substitution](Recast.lean), with the pass bit obtained by checking whether M is empty. Retaining the results of further tests can distinguish the two states. The proof covers the logical implication, composition and shrinkage. The numerical observations require separate checks.

The next experiment fixed 36 and found entry 585 essential with 761 other corrections. **Deleting 585 from the final 527-entry patch still left every visible row correct.** Deleting 36 reopened row 10. That falsifies the inference from local necessity to necessity after an intervening change of context. The patch also fixed all four original held-back failures on this sender while breaking one previously correct held-back row.

Across the 180 promoted comparisons, 98 started with identical *full* failure sets (46 ordinary, 52 analytic). The remaining 82 agreed only on overall failure. This stronger comparison is a post hoc reading of already paid observations. It adds no credit to the frozen score.

## Performance and dependence

| Registered check | Ordinary, six models | Analytic, six models |
|---|---:|---:|
| Visible failures before → after | 47 → 0 of 183 | 47 → 0 of 184 |
| First retained pair both necessary, minimum 3 | 0 | 4 |
| Corrected entries, Compass / best alternative | 3,106 / 2,536 | 681 / 506 |
| Savings against best, minimum +6 | −570 | −175 |
| Savings against best causal control, minimum +3 | −130 | −12 |
| Held-back failures before → after | 24 → 8 of 91 | 24 → 10 of 92 |

All methods had the full original as a fallback. All 156 final patches passed the visible test and all twelve unchanged controls returned an empty patch. The ordinary panel failed the preregistered dependence requirement, which is part of gate validity. Zero qualifying pairs refers only to the first retained pair tested per sender. Both panels had zero clipped intervention signal. Removing conditional promotion and restarting directly used fewer entries in each. Reversed hierarchical deletion and reversed divide-and-conquer returned identical winning patches on every sender.

Analytic sender 278102 is the strongest positive example. The final patch restored entries 11, 18, 60, 79, 80 and 83 out of 217. Removing the first promoted entry, 80, reopened rows 6 and 18. Removing the second, 11, reopened row 25. The first pass used twelve entries and the best simple deletion used nine. Yet the six-entry patch fixed only one of four unseen failures. Local dependence is demonstrable even where generalization remains poor.

**Where the budget went.** Eleven of twelve searches used their entire 128 proposals in the first pass and returned the same patch as the first-pass control. The ordinary passes promoted 11, 12, 11, 12, 12 and 11 entries. The analytic passes promoted 14, (11, 5, 5, 5, 5, 5, 2), 15, 14, 14 and 16 entries in sender order. Only 278102 reached a restart. The [audit](recast_audit.json) includes partial passes and other controls. Depth alone overstates how much of a discovery survives revision.

## Costs and fresh behavior

Each block below reports total restored entries, actual overlay bytes, logical terminal calls and held-back rows fixed / newly broken. Each panel started with 24 held-back failures. The two-byte count per sender and ten bytes per entry measure transport of corrections. They exclude the shared archive and harness. Terminal calls include assays, validation, negatives, pair deletions where required and fresh evaluation. Each includes a local inverse check. Methods could share physical evaluations of identical queries.

| Method | Ordinary entries | Bytes | Calls | Fixed / broke | Analytic entries | Bytes | Calls | Fixed / broke |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `learn` | 3,106 | 31,072 | 27,996 | 17 / 1 | 681 | 6,822 | 27,983 | 15 / 1 |
| `cold` | 3,287 | 32,882 | 27,630 | 18 / 2 | 802 | 8,032 | 27,615 | 16 / 2 |
| `shuffle` | 3,310 | 33,112 | 27,630 | 18 / 2 | 811 | 8,122 | 27,615 | 18 / 0 |
| `remove` | 2,976 | 29,772 | 27,630 | 17 / 2 | 669 | 6,702 | 26,158 | 14 / 3 |
| `first` | 3,106 | 31,072 | 27,630 | 17 / 1 | 687 | 6,882 | 26,220 | 16 / 1 |
| `full` | 4,896 | 48,972 | 4,572 | 24 / 0 | 1,302 | 13,032 | 4,431 | 24 / 0 |
| `linear` | 4,896 | 48,972 | 27,630 | 24 / 0 | 1,129 | 11,302 | 25,073 | 22 / 2 |
| `halves` | 2,659 | 26,602 | 27,630 | 14 / 2 | 509 | 5,102 | 26,871 | 14 / 2 |
| `halves_rev` | 2,536 | 25,372 | 27,630 | 15 / 1 | 506 | 5,072 | 27,615 | 15 / 1 |
| `ddmin` | 4,089 | 40,902 | 27,630 | 21 / 1 | 906 | 9,072 | 27,615 | 20 / 1 |
| `ddmin_rev` | 4,042 | 40,432 | 27,630 | 19 / 1 | 931 | 9,322 | 27,615 | 19 / 2 |
| `divide` | 2,659 | 26,602 | 27,630 | 14 / 2 | 509 | 5,102 | 26,871 | 14 / 2 |
| `divide_rev` | 2,536 | 25,372 | 27,630 | 15 / 1 | 506 | 5,072 | 27,615 | 15 / 1 |

The largest Compass overlay on any sender used 7,292 bytes. The [run](recast_cost.json) took 36.53 seconds wall, 15.29 seconds CPU and peak RSS 447.51 MiB. The archive used 1,270,848 bytes and the full records used 4,974,426. The primary score measures small exact patches for known cases. Across the disjoint cases, full restoration fixed all 48 with no regressions, at greater transmission cost and far fewer calls. No patch was installed.

## Verification

From this directory run `bash recast.sh replay` then `bash audit_recast.sh`. The first reproduces the frozen choices, proof receipt, costs binding and measured outcomes. The second mounts both stored versions, decodes the transferred rule, checks the issued experiments and all 11,235 distinct within-sender query records, reconstructs sparse overlays, and recalculates terminal answers and inverses using integer shear arithmetic. It shares the native coefficient generator. Both checks passed. Keep the negative decision and the counterexample together.
