# Catalytic Scientist XI · A failed return can rule out every model we have

FRAME: readout
OFF-FRAME: certify a fresh return using three observed inverse constraints
CARRIER: catalytic_tape
REPRO: bash chisel.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn contradictory inverse measurements into executable test programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native CPU software, forward recontact and local instrument edits, no hardware claim

Research-Gate: diagnostic negative result for compass-counterfactual/095. STOP_LOCAL_TUNING.

**The Compass used three failures to find an equation its current models could never satisfy.** On four tapes a second equation mattered under the frozen definition. On the full trial the controller returned 498 of 986 remaining tapes, behind simple error minimization at 509 and a canonical start at 536. Keep the executable evidence. Retire this controller.

[Protocol](CHISEL_TEST.md) and [plan](../../../../_research/gates/compass-counterfactual/095.plan.json) frozen at `5964c3d1f` · [result](../../../../_research/gates/compass-counterfactual/095.result.json) · [gate](chisel_gate.json) · [V5 archive](chisel.holo) · [records](chisel_records.json) · [independent audit and four paths](chisel_audit.json)

## A decision that temporarily made the fit worse

On Euler capture **211095, row 929** the best available map missed its known inverse targets by seven integer ticks in total. All 13 starting maps made the same one-tick mistake in the first coordinate. The controller found that fact without seeing the original. Its first edit fixed the coordinate. One more coordinate was still wrong in every map, including the new one.

| Step | Equation on all maps available before the edit | Maps | Lowest error among 12 options | Error after chosen edit |
|---|---|---:|---:|---:|
| 1 | −e₀ = 1 | 13 | 2 | 2 |
| 2 | −e₁₂ = 1 | 14 | 2 | **4** |
| 3 | −e₃ − e₁₂ = 1 | 15 | 0 | 0 |

Each chosen edit moved the left side to zero. **Only one of the twelve options broke the second equation in the desired direction.** Direct minimization took another option. The Compass accepted the extra two ticks, derived the third equation on the enlarged set, and recovered the exact original on its fourth forward challenge. Freezing the first equation, limiting the run to one edit, starting cold, and minimizing error directly all failed on this row. The linear-only version succeeded.

This is a concrete use of the [094 obstruction](replant.md) before revealing the answer. The step from error two to four is especially informative. A search that keeps only the nearest explanation can discard the experiment that reveals the next constraint.

## What was supplied and what the Compass found

An interrupted EigenBuddy V4 handoff leaves an endpoint X = A(w) and a rounded model C. The sender A can answer forward questions. Its original w and full parameters are hidden from the controller. The first three submitted originals were the canonical inverse z, the earlier signed reflection r, and the closest-model vote s. An unsuccessful return still gives Y = A(z), V = A(r) or B = A(s). There were three distinct requests on 956 of 986 unresolved rows. Repeats were charged.

For every candidate map M, stack the known errors

\[
 e(M) = \big(M^{-1}(Y)-z,\ M^{-1}(V)-r,\ M^{-1}(B)-s\big).
\]

A correct inverse must give zero. The controller used exact integer elimination to find a polynomial with

\[
 p(0)=0,\qquad p(e(M))=k\ne0\quad\text{for every current }M.
\]

This excludes every current map. A linear equation also excludes their affine combinations in error space. A quadratic one excludes the origin from the affine hull **in feature space**. For example, errors ±1 both have square one but their midpoint is zero. Breaking an equation allows progress and supplies no guarantee about X.

- **Supplied by the experiment designer.** The error coordinates, feature order (linear, squares, products), proposal generator, priority rule, three-step budget, final election, and acceptance test. Each step offered twelve reversible edits near predicted rounding thresholds. An edit adds a sub-tick bias to one previously untouched shear output before rounding, shared across all four paths for that row.
- **Computed from the replies by the Compass.** The coefficients and constants, which offered edit to take, each subsequent equation on the enlarged set, and the elected executable program. It preferred reductions in the absolute value of the polynomial, then minimized known L1 error. The best fresh proposal could come from an earlier step. There was no new parameter training, autonomous invention of this search algorithm, or persistent promotion.
- **Checked independently.** Each elected original had to reproduce X under A. The audit checked actual equality to w, recalculated the integer trajectories and equations, and reconstructed all twelve choices at each selected step of the four dependent paths. [Lean through FormalGen](Chisel.lean) checked the conditional algebra, undo and admission argument. The numerical audit establishes the facts about the captures.

Initially there were 845 linear witnesses, 122 requiring a quadratic feature, one search without a witness and 19 exact fits. Across 2,111 edits, 2,110 had equations and 1,478 moved the observable toward zero. The observable changed the immediate choice relative to direct descent at the same parent 493 times. A same-location alternative preserving the observable existed for 515 of the preferred edits. This overlap is descriptive, with no randomized assignment.

## Capability and competition

One trial on four fresh native CPU captures of each family, 1,024 tapes each. The first three shared calls left 1,469 → 645 → 384 Euler failures and 1,791 → 946 → 602 analytic failures. The next table counts **additional exact returns** on those remaining cases, one final forward challenge per method per row.

| Method | Euler / 384 | Analytic / 602 | Total / 986 |
|---|---:|---:|---:|
| Start from C alone, same edit scales and rule | **251** | **285** | **536** |
| Freeze first equation | 234 | 271 | 505 |
| Rotate equation coordinates | 233 | 271 | 504 |
| Direct L1 minimization | 238 | 271 | 509 |
| Linear equations only | 232 | 267 | 499 |
| **Recompute equations** | **232** | **266** | **498** |
| 36 extra independent siblings | 181 | 249 | 430 |
| Stop after one edit | 177 | 213 | 390 |
| Best fresh starting inverse | 84 | 140 | 224 |
| Earlier one-tick branch | 58 | 91 | 149 |

Including the prefix, the recomputed policy reached 3,944/4,096 Euler and 3,760/4,096 analytic, or 7,704/8,192. It won 18 head-to-head disagreements with direct descent and lost 29. The 13 initial inverses already contained the original on 405 rows. Among the remaining 581, the adopted paths contained 263 correct new answers and the election returned 257. **Direct descent also returned 249 of those 257.** The reversible edits account for most of the new reach. Novelty here is relative to those 13 starting inverses for X, with no claim about the entire language of 094.

| Required in each family | Euler | Analytic |
|---|---:|---:|
| At least 4 novel exact returns | 135 | 122 |
| At least 2 dependent returns | 3 | **1** |
| At least +4 over best comparator | −19 | −19 |
| At least 2 causal gain after flooring at zero | 0 | 0 |
| Zero control faults | 0 | 0 |

Analytic failed the dependency minimum. That is why the registry marks it invalid. No incorrect original was released. Both families failed the competitive and intervention margins. No variants were tuned after opening the trial.

## The four dependent returns

The frozen criterion required a novel exact return, successive active equations on the elected path with the second recomputed after the first was broken, and failures of both the one-edit and frozen-equation controls. An active equation need not change the choice relative to direct descent.

| Capture and row, zero-based | L1 error on elected path | Local minima at those same parents | Other winning methods |
|---|---|---|---|
| 211095 / 929 | 7 → 2 → 4 → 0 | 2, 2, 0 | Linear |
| 212095 / 192 | 8 → 5 → 6 → 0 | 5, 5, 0 | Linear |
| 213095 / 99 | 3 → 6 → 5 | 2, 4 | Linear, direct, rotated, cold |
| 215095 / 983 | 11 → 7 → 7 → 8 | 7, 7, 7 | Linear, cold, extra siblings |

Only the last two cases have an active adjacent pair where **both** choices changed. Direct descent found another route on one of them. The same-parent columns isolate a local decision, while the complete comparator starts over from its own initial state. All four also succeeded with linear features. There is no evidence here that these repairs require nonlinear features.

## Why fitting the past cannot certify the next return

The independent reconstruction gave the following post-score cross-check. A joint fit means the elected program exactly explains the three prior replies.

| Elected program | Correct original | Wrong proposal rejected | Total |
|---|---:|---:|---:|
| Joint fit | 400 | 224 | 624 |
| Still has residual errors | 98 | 264 | 362 |
| Total | 498 | 488 | 986 |

**A perfect explanation of the probes was neither necessary nor sufficient to return the target.** Local edits need not correspond to actual sender parameters. But this discrepancy persists even among ordinary, unedited senders. Six of the 19 starting fits were wrong. The audit reconstructed a second native model in each case, with the same projected parameters, reproducing all three distinct forward pairs and mapping a different in-bounds original to X.

| Capture | Row / alternative model index |
|---|---|
| 211095 | 22 / 6 |
| 213095 | 685 / 6 |
| 215095 | 1006 / 11 |
| 217095 | 208 / 12 |
| 218095 | 45 / 12 and 364 / 6 |

For each such row, two possible senders give the same visible record and require different returns. Any deterministic rule using only that record gives the same answer in both worlds and fails in at least one. This is a **row-level** impossibility. It leaves open the use of information shared across tapes, a stored lossless generation, or another discriminating probe. It does not establish ambiguity on all 224 rejected fits. The [Primon study](../knowability_engine/line/REPORT.md) poses a related question about distinguishing explanations of an entire record.

The useful change of objective is to identify the **answer**. Given the explanations consistent with a record, group them by their implied original for X. A new question has decision value if its replies can separate groups that would require different returns. A costly test that only distinguishes models within one group may contribute nothing. The six native pairs are counterexamples for theory and development only. A future gate needs new senders, priced information access, a direct alternative and an intervention removing the link between the question and target disagreement.

## Capture ledger

| Capture | Unresolved | Recomputed | Novel | Dependent | Direct | Cold |
|---|---:|---:|---:|---:|---:|---:|
| 211095 | 85 | 54 | 27 | 1 | 55 | 63 |
| 212095 | 95 | 60 | 31 | 1 | 62 | 63 |
| 213095 | 114 | 65 | 40 | 1 | 64 | 67 |
| 214095 | 90 | 53 | 37 | 0 | 57 | 58 |
| 215095 | 144 | 61 | 27 | 1 | 62 | 79 |
| 216095 | 110 | 53 | 25 | 0 | 53 | 54 |
| 217095 | 157 | 71 | 32 | 0 | 72 | 63 |
| 218095 | 191 | 81 | 38 | 0 | 84 | 89 |

Eight random FP64 V4 sender captures with FP32 parameter projections and Q16 tapes, four Euler (half-width 7, ten steps) and four analytic (half-width 6, six steps). These are exact counts for those captures. The rows within a capture share a model. No population extrapolation or deployment claim. Use the authoritative generation when available.

## Resources and replay

| Cost | Euler | Analytic |
|---|---:|---:|
| Sender rows per method including shared prefix | 6,594 | 7,435 |
| Physical sender rows across all ten arms | 10,050 | 12,853 |
| Query bytes per method | 1,688,064 | 1,903,360 |
| Reply bytes per method | 738,528 | 713,760 |
| Additional elected program bytes | 98,304 | 154,112 |
| Recomputed / direct options evaluated | 9,060 / 9,012 | 16,272 / 16,152 |
| Cold / extra sibling options | 12,192 / 13,824 | 20,148 / 21,672 |
| Frozen / rotated / linear / one edit | 9,060 / 9,084 / 9,060 / 4,488 | 16,272 / 16,236 / 16,248 / 7,116 |

All methods shared a prefix including twelve siblings. The edit cap was 36 per unresolved row. Early stopping at exact fit meant cold used 32,340 options against 25,332 for recomputation. The cold win holds under equal caps and forward calls. It does not establish better efficiency per evaluated option. Direct descent used 25,164. The initial and one-tick comparators required no additional maps.

The [score receipt](chisel_cost.json) records 85.05 seconds wall, 30.60 seconds CPU, 447.51 MiB peak by the harness, a 701,632-byte archive and 2,006,547-byte records file. The [sealed inputs](chisel_ledger.json) bind the scoring code. The CAT_CHAT frame carries the starting map and up to three edits in 256 bytes per unresolved row. V5 cold replay and undo were checked before releasing a tape. Each proposal was sealed before scoring. Valid originals and one-tick corruptions supplied admission controls. The replay and separate audit are verification work outside the single scored trial.

From this directory run

```bash
bash chisel.sh replay
bash audit_chisel.sh
```

The first rebuilds the proposals and checks the archive and receipts. The second reads the frozen experiment, reconstructs trajectories with separate arithmetic, checks the equations and native countermodels, and verifies the saved audit. See [controller](chisel.py), [handoff](chisel_lab.py), [runner](chisel_run.py), and [auditor](audit_chisel.py).
