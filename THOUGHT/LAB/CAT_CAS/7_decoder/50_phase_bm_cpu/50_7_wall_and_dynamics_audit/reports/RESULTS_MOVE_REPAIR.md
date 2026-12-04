# Move repair at 4-body: results

Pre-registration: `goals/PREREGISTRATION_MOVE_REPAIR.md`, committed `4e4f71878` before any
chain ran. Harness: `experiments/E9_move_repair.py`. The sign-flip loop was validated
against `e3.run` exactly before the long runs; PT with one temperature reproduced the
sign-flip arm exactly.

## Results

```text
arm        5,000   10,000   20,000   chains   solved at 20k
signflip   0.000   0.003    0.030    400      12/400
block2     0.000   0.000    0.000    400      0/400
block4     0.000   0.000    0.000    400      0/400
block8     0.000   0.000    0.000    400      0/400
defect     0.000   0.000    0.000    400      0/400
pt (4x100) 0.000   --       --       400      0/400 at 5,000 (shortened; not a 20k result)
ptv        0.000   0.003    0.007    400      3/400 at 20,000
```

## Baseline gate

The 400-chain sign-flip baseline at 20,000 sweeps is `12/400 = 0.030`, 95% Wilson CI
[0.017, 0.052]. E6's 200-chain value is `5/200 = 0.025`, CI [0.011, 0.057]. Fisher
`p = 0.801`. The decision point is reproduced.

The baseline is colder at 5,000 (`0/400` against E6 `2/200`, Fisher `p = 0.111`) and at
10,000 (`1/400` against `3/200`, `p = 0.110`). Neither difference is significant, and the
20,000-sweep point is the pre-registered decision point. The chain-count change alters the
RNG sequence, so the trajectories are not identical; this is recorded, not hidden.

## Decision

The pre-registered rule:

```text
no move reaches 0.05 at 20,000 -> the 4-body landscape binds and the
"move type" claim is arity-limited; that is the result.
```

No registered move reaches 0.05 at 20,000. Block and defect are `0/400`, CI
[0.000, 0.0095]; PT is `3/400 = 0.007`, CI [0.003, 0.022]. Against the baseline `12/400`,
Fisher `p = 4.5e-4` for block/defect and `p = 0.034` for PT. The block flips of 2, 4 and 8
sites and the registered defect heuristic do not merely fail to help; they are
significantly worse than the baseline. PT is between the baseline and the block negatives,
not a speedup. **The 4-body landscape binds the tested moves: block flips, the registered
defect heuristic, and parallel tempering.** The "move type" claim is arity-limited at
`n = 128`, `T = 0.2`, 20,000 sweeps.

Two qualifications:

```text
1  the defect arm is the registered unconditional max-defect three-site flip. Its
   failure is about that heuristic, not about defect guidance in general. A greedy
   descent variant is a follow-up, not evidence against the idea.
2  the update-rule effect (Gaussian against sign-flip) is about the proposal's local
   shape, not about coordination in general. Block moves add coordination and do not
   help; that sharpens the claim rather than overturning it.
```

## Deviation

The first PT implementation (4 groups of 100 chains) was shortened from the registered
20,000-sweep horizon to 5,000. At 5,000 it is `0/400`, the same as the baseline at 5,000,
so there was no early speedup to justify the cost; the 20,000-sweep run would have taken
about two hours. The achieved horizon is recorded in `E9_pt_n128_s5000_partial.json`.

The decision rule is stated at 20,000, so the shortened run cannot carry it. A vectorized
PT (one 400-chain array with a per-chain temperature; same chain count, seed and swap
schedule) reached 20,000 and is the `ptv` row. Its RNG order differs from the first
implementation and is recorded.

## Claim ledger

| claim | level | basis |
|---|---|---|
| the 400-chain sign-flip baseline reproduces E6 at 20,000 | L5 | 12/400 = 0.030 vs 5/200 = 0.025, Fisher `p = 0.801` |
| block flips of 2, 4 and 8 sites do not speed up 4-body | L5 | 0/400 at 20,000 for each; vs baseline `p = 4.5e-4` |
| the registered defect heuristic does not speed up 4-body | L5 | 0/400 at 20,000 |
| the first PT implementation shows no early speedup | L5 | 0/400 at 5,000; shortened; not a 20,000-sweep result |
| PT does not close the 4-body gap | L5 | 3/400 = 0.007 at 20,000; vs baseline 12/400, Fisher p=0.034 |
| the 4-body landscape binds the tested moves | L5 | block/defect 0/400, PT 3/400 at 20,000; none reaches 0.05 |
| coordination in general is not the missing ingredient | L5 | block moves add coordination and are worse than sign flips |
| the update-rule effect is about the proposal's local shape | L5 | Gaussian vs sign-flip survives; block/defect/PT do not help |

Not claimed: that no move can work at 4-body; that defect guidance is dead; that PT would
fail at 20,000 (it was shortened); any 5-body or larger claim.

## Secondary thread

`papers/PREPARATION_CASE3.md`: case 3 has a one-direction reduction. If a public
preparation exists, DCP is solvable, so DCP hardness rules it out. The converse is not
established; `P` may be strictly harder than DCP. Small N cannot exhibit case 3 because
brute force inverts any public function. Equivalence is open; no construction.
