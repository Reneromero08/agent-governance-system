# When the answer becomes a sample

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic productive access and stopped planning comparison for compass-counterfactual/046

**Two successive access gains in 14 cases. All four alternatives found
the same 14.** Anticipating what a measurement produces earned 60
additional credits in cascade and 15 in parallel. The minimum was 16
on each. **STOP_LOCAL_TUNING** on this planner. The persistent Compass
goal was verified active after scoring.

[Plan](../../../../_research/gates/compass-counterfactual/046.plan.json) ·
[Protocol](REAGENT_TEST.md) · [Registry](../../../../_research/gates/compass-counterfactual/046.result.json) ·
[Sealed paths](reagent.holo) · [Witnesses](reagent_ledger.json) ·
[Scores](reagent_pairs.json) · [Earlier static restriction](bearing.md)

## How one experiment made the next possible

Parallel case 317 began with two gray samples, 64 and 192. The
[planner](reagent.py) could name any byte but could only submit samples
it held. It chose the following sequence without an intermediate target.

| Submitted | Produced | Remaining possible functions |
|---|---:|---:|
| 192, 64 | 0 | 104 |
| 0, 192 | 224 | 6 |
| 64, 224 | 40 | 1 |

The first sample made the second experiment possible. The second made
the third possible. Before each new call a rival survived the entire log
and agreed on **every** pair at the preceding preparation depth. Removing
the relevant product left that rival indistinguishable even on all pairs
of the remaining stock. In the final step, process 318 predicted 89
instead of 40. The live recipe took three calls. Rebuilding from the log
after disposal took six. The earlier information sufficed to reconstruct
the missing material at a price.

The Compass chose an adaptive recipe, including the intermediate products
to feed back. I supplied two-call optimization, execution semantics, the
catalog, and the exact-identification objective. The bench executes real
[Pillow operations](reagent_bench.py). Its sample restriction is simulated.
Allowing direct input of arbitrary bytes would dissolve this barrier.
No new primitive, learned optimizer or change to neural weights is claimed.

## Outcomes

Each layout enumerated 1,728 pipelines. Exact duplicates were collapsed
within layout. The sum of layout cases counts any cross-layout overlap
twice. One credit per fully identified function per deadline through eight.

| Strategy | Cascade credits | Calls | Parallel credits | Calls |
|---|---:|---:|---:|---:|
| Compass | 8,205 | 3,950 | 5,237 | 2,444 |
| Forecast with fixed stock | 8,086 | 4,038 | 5,222 | 2,459 |
| Immediate certification | 8,135 | 4,009 | 5,200 | 2,486 |
| Minimum collisions | 8,145 | 3,984 | 5,212 | 2,451 |
| Reply entropy | 8,142 | 3,981 | 5,206 | 2,457 |

| Exact identifications | Cascade / 1,417 | Parallel / 893 |
|---|---:|---:|
| Original stock, all possible readings | 844 | 437 |
| Retain facts, remake inputs from logs within eight calls | 1,274 | 787 |
| Live | 1,291 | 815 |
| Unlimited preparations, post hoc upper bound | 1,291 | 819 |

There were 445 and 424 qualifying links. Of eight and six longest
chains, six per layout ended in exact identification. No three-link
chain appeared. All five policies had identical two-link case sets.
The preparation interface explains the ability to chain. The planning
comparison measures how quickly the learner resolved cases. The two
results should be credited separately.

Rebuilding every live query from earlier recorded reactions cost 5,620
and 3,683 calls and reproduced every answer. Cold credits were 6,758 and
4,223 within the budget. These are shortest logged preparations per query,
not an optimal cold strategy across unknown reactions. The Compass used
312,921 and 235,033 simulated prediction cells, compared with 35,373
and 171,944 for the respective strongest alternatives. Public catalog
creation covers 113,246,208 output cells per layout before deduplication.
The recording driver including all arms, controls, seal and audit took
7.62 seconds elapsed, 420,704 KiB peak RSS. Imports, separate independent
replay and post hoc work excluded. No compute speedup claim.

## What no planner can do

For an operator F and stock S let R be all outputs obtainable from S
by finite compositions of F, including S. **F and G give the same result
on every possible recipe exactly when they agree on R × R.** In one
direction, combine the two recipes for any reachable pair. In the other,
induct up the expression tree. An adaptive observer faces the same
transcript, since after equal answers its next recipe is the same.
This extends to any deterministic binary operation with these access
rules. A mutable apparatus or an independent sample source changes the
premises. FormalGen checked the locked [Lean theorem](Reagent.lean)
and Lean reported no axiom dependencies. The proof covers this criterion.
The finite counts come from [separate code](reagent_closure.py).

The post hoc check takes every obtainable reading in parallel, then
adds every product until the true function is isolated or stock closes.

| First identifying input depth | 0 | 1 | 2 | 3 | 4 | Impossible |
|---|---:|---:|---:|---:|---:|---:|
| Cascade | 844 | 422 | 23 | 2 | 0 | 126 |
| Parallel | 437 | 366 | 10 | 2 | 4 | 74 |

Of 204 live failures, **200 survive unlimited experimentation**. The
remaining four parallel cases (13, 14, 609, 610) all require depth four.
All four reached two candidates within three calls and then took only
constant readings. Requiring each step to distinguish hypotheses can
miss preparations that matter. In fact 29 and 12 solved cases included
a constant preparation. This observation alone does not prove necessity
of those specific actions.

The next structural question is whether the learner can recognize its
own closed stock and discover a complementary process that supplies
exactly the missing experiment, with no supplied partnership or order.

## Verification

Plan ea3262fe4 and code c981a2eba preceded the census. The graph lead
[_refactor/DECISION_PROBE.md](../../../../_refactor/DECISION_PROBE.md)
motivated scoring the objective. The [NEO card](../../../../_refactor/handoffs/NEO-20261222053945.md)
reports a separate application of Compass probe selection. No NEO results
enter these scores. OpenCode Go DeepSeek Flash reviewed alternatives and
causal checks in exploration, work and adversarial review. I chose the
protocol, implemented it and verified results. No workers received sealed cases.

The [independent checker](verify_reagent.py) regroups histories, rescores
actions, executes each composed Pillow operation, checks full tables and
aliases, replays all cold histories, and checks rival witnesses. The
[driver](audit_reagent.py) regenerated the exact seal, ledger and prices.
Reversing hypothesis order preserved every live query. Beside this report
run each with ../../../../../../.venv-linux/bin/python -B -W error

* verify_reagent.py
* audit_reagent.py check
* reagent_closure.py
* reagent_proof.py
