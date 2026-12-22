# The learner composed 11 exact programs. Threshold interpolation won the remaining family.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bytecode.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer of a learned language across anonymous image operators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim

Research-Gate: diagnostic language expansion with a failed competitive criterion for compass-counterfactual/035

**STOP_LOCAL_TUNING.** One [preregistration](BYTECODE_TEST.md) at
`665151077`, [implementation](byte_induction.py) frozen at `d29ce790e`.
The preflight passed. [Plan](../../../../_research/gates/compass-counterfactual/035.plan.json)
and [decision evidence](../../../../_research/gates/compass-counterfactual/035.result.json).
No second census. The earlier cube study [034](../../../../_research/gates/compass-counterfactual/034.stop.json)
was interrupted at the user's request and yielded no scored target record.

## What the learner did

It saw only byte arrays, an output array, endpoints 0 and 255, and
D(x,y) = max(x-y,0). It found a source table inconsistent with one
register and enumerated branching expressions. Among 680 distinct
sample behaviors it selected four exact composite programs. It received
no names. The [library](bytecode_library.json) was sealed before the
12 target tasks. All four programs matched a source operation on all
65,536 byte pairs. The fifth source operation was already D.

| Learned call | Postfix program | Meaning recovered after fitting |
|---|---|---|
| 1 | `11a-b--` | clipped sum |
| 2 | `11a-ba---` | maximum |
| 3 | `11ab--ba---` | absolute difference |
| 4 | `aab--` | minimum |

Here 1 loads 255. For instance call 3 constructs the two directional
differences and adds them by subtracting both from 255 and complementing.
Only one direction can be positive. On the first channel task the learner
wrote `[4,[3,b,d],[3,a,c]]`. The two calls to 3 run on different pairs,
and 4 combines their answers. Each target has calibration examples.
Transfer means reusing the instruction library during fitting.

The starting language can apply D to its register and any raw operand,
in either order, indefinitely. On black and white inputs, the last
variable used on the right forces zero when white. One used on the left
forces zero when black. Constant operations afterwards cannot restore a
dependence on other variables on that slice. Every target admits both
answers on every such slice, checked exhaustively. This rules out every
length of the original language. Branching and reuse remove the
obstruction. I supplied those mechanisms, the enumeration strategy,
the loss function and the example families. The learner supplied the
expressions and their compositions. There is no neural model or custom
transition builder in this test.

## Frozen outcomes

| Held-out family | Learned | Fixed branching | Fixed short macros | Interpolation | Margin over best |
|---|---:|---:|---:|---:|---:|
| Channel changes | 4/4 | 0 | 0 | 0 | +4 |
| Adjacent changes | 4/4 | 0 | 1 | 0 | +3 |
| Changes in extrema | 3/4 | 0 | 0 | 4 | -1 |

Each task requires exact agreement on the five-level grid, 8,192 fresh
tuples and all designated RGB byte windows from three archived Lab
images. The learner returned no expression for the change in the maximum
of two three-sample patches. All emitted live programs passed. The gate
required at least three solves and a margin of two **in each family**.
The latter failed. Renaming and reversing examples changed no program
or score. [Pairs](bytecode_pairs.json) · [Sealed programs](bytecode_programs.json)
· [Errors by dataset and knockout](bytecode_ledger.json).

Cold deletion leaves raw inputs, all examples for the new task, full
branching and the entire budget. It solved zero. Its language can
express all inlined solutions. This is a search result under the frozen
64-expression beam. Single deletions left 11 solves without clipped
sum, 9 without maximum, 6 without absolute difference and 7 without
minimum. At least one single deletion lost a solve in each family.
The fixed short library gets 16 automatic macros without source labels.
The comparison measures the value of supervised source synthesis and
reuse together. No claim that every other fixed search fails.

## Why the analytic competitor could not be beaten on extrema

I overlooked a ceiling when choosing the third family. For any byte
threshold t, thresholding the minimum is AND of the thresholded inputs,
and thresholding the maximum is OR. Call the two patch extrema u and v.
Their threshold indicators disagree on exactly |u-v| levels. At every
level the Boolean table gives exactly this disagreement, scaled by 255.
Summing the interval widths therefore recovers the required absolute
change for **every** pair of patches. A strict accuracy margin over that
control was mathematically impossible in this family.

Order matters. For two channels changing from (0,100) to (100,200),
the maximum individual change is 100. Taking the union of the two
threshold disagreement intervals counts 200 levels. The intersection
counts zero instead of the minimum change of 100. The same issue occurs
on the adjacent triple (0,100,200). This explains why the shortcut has
different reach across families. The original decision stands.

## Cost and verification

| Family | Live vector subtractions | Cold | Fixed short | Live scalar subtractions for fitting | Scored tuples per arm |
|---|---:|---:|---:|---:|---:|
| Channel | 307781 | 83137 | 2399999 | 56231556 | 8998368 |
| Adjacent | 205114 | 66382 | 1946115 | 29325324 | 12540608 |
| Extrema | 477466 | 80198 | 2400000 | 88247172 | 8998368 |

Each live family pays 2,225 source vector subtractions on 132 rows plus
all expanded target work. Fit limit 2.4 million per family. Cold used
less work because its search stalled. The analytic control needs zero
fit subtractions and sorts each test tuple. Its interval sums covered
43,235,220, 42,999,318 and 43,235,220 component positions respectively.
These counts are different operations. Live programs used at most 61
expanded subtractions. One run used 11.34 CPU seconds for induction and
4.96 for grading, including all controls, with peak RSS 420,704 KiB.
The independent check took 6.13 CPU seconds. Deterministic replay
matched all four artifacts. No inference about general speed follows.

Beside this report run the [independent interpreter](verify_bytecode.py)
and [byte replay](audit_bytecode.py) with the repository Python.

```bash
py=../../../../../../.venv-linux/bin/python
"$py" -B -W error verify_bytecode.py
"$py" -B -W error audit_bytecode.py check
```
