# A changing instrument can escape a constant sensor

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_return_lens.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning to change the measured loop when motion preserves a blind spot
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic competitive loss and failed all-family criteria for compass-counterfactual/029

[Preregistration](RETURN_LENS_TEST.md) · [Capability](orbit_capability.result.json) · [Competition](../../../../_research/gates/compass-counterfactual/029.result.json) · [Persistent objective](REFLEX_TEST.md)

## Decision

STOP_LOCAL_TUNING. One continuous census per family, all 36 machines retained.
Maximum strict depth two on two machines, depth one on 31, zero on three.
Neither strict second discovery depended on the immediately preceding
parent update. All four all-family capability decisions are false.
The learner also lost to the best preregistered rival in every family.

We supplied a programmable first-return parity detector. Compass selected
what to measure by editing previously purchased loops, including failed ones.
It kept the earlier readings, chose the next experiment without a human
schedule and used a private NativeEigenCore to predict the fraction of tied
pairs it would split. It updated after every edit and restored weights and
history through .holo. Only weights carried to the next device, with the same
028 warm start for each family. The 027 chooser could ask eight questions
and had to identify a worker uniquely. FormalGen checked two locked
[Lean statements](ReturnLens.lean) on transport of return times and rejected
the changed statement. Those laws justify pruning rotations of constant
columns. They certify neither the learner nor its empirical conclusions.

| Family | Workers | Initially constant rescued | Strict depth two | Live | Frozen | Reset per device | Random | Motion | Best rival |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ring5 | 420 | 4/4 | 1 | 136 | 78 | 136 | 131 | 142 | 155 rotation with balanced decoding |
| grid7 | 588 | none available | 0 | 237 | 182 | 205 | 204 | 374 | 374 motion |
| layer5 | 660 | 8/8 | 1 | 160 | 25 | 58 | 177 | 120 | 200 rotation with balanced decoding |

Escaping a constant detector required a new split and at least one exact
identification. Motion alone cannot do this. Live gained 40 and 77 identities
on those ring and layer devices. Grid had no such draw. This leaves the
third family untested for escape and fails the coverage rule. Do not
replace the draw. Random edits also recovered 39 and 88 identities on
the respective subsets. The new interface itself explains access.

Descriptively live got 533/1668 against frozen 285, reset 399 and the
family-wise strongest rivals 729. Continuing updates beat both Eigen controls
by at least six identities on grid and layer. Ring tied reset. No pooled
pass, confidence interval or cross-family weight reuse. Live needed 5,305,543
primitive actions against 2,608,618 for those rivals.

## What actually depended on an earlier experiment

Both chains began at the constant XYXYxy. Both used yXYXYxy, reached
by prepending inverse Y. Machine indices and worker labels start at zero.

| Machine | First pair | Child | Second pair | Min edits for the two pairs |
|---|---|---|---|---|
| ring5 6 | 0,6 | yyXYXYxy | 0,10 | 1 then 2 |
| layer5 8 | 0,11 | XYXYxyy | 0,3 | 1 then 2 |

On layer5 8 the first edit failed, the next changed the loop and broke
a tie, and a cyclic shift transported that distinction to a different pair.
The two chains used different edits on the same successful parent.
Removing the parent's use as an operand while retaining readings and
allowing repurchase lost the second pair under same-budget replanning.
Skipping only its update retained the second split in both cases.

Of 138 successful parent-child links, 31 lost their pair when the operand
was cut, two also passed both minimum-distance tests. Only one link lost
its pair on skipping a parent update (grid7 9, XYxyXX to XXYxyXX).
It survived the operand cut. No joint necessity. This is local to the
specified policy, witness and deadline. One update ablation does not
remove the effects of all earlier training. Depth counts edits here,
so word-length certificates from 028 are not interchangeable.

## Inference from the sealed traces

Two distinct objectives live on the same partition. In a block of size
n, a split into a and b removes ab pairs. The change in unique identities
is [a=1]+[b=1] for an initially unresolved block. A 2+2 split removes
four pairs and identifies nobody. A 1+3 split removes three and identifies
one. This reversal holds even with perfectly predicted immediate gains.
Singletons are an upper bound because the decoder has a question budget.

On ring5 machine 0, live ended with 12 singletons, five doubles, one
triple and two blocks of five. That leaves 28 tied pairs and 12 diagnoses.
Rotation left 18 singletons and one block of 17, hence 136 tied pairs
and 16 diagnoses with the same decoder. Across all machines the live
banks allowed at most 534 unique workers. The decoder got 533. Even a
perfect decoder on those banks cannot close the gap. These are post-hoc
bounds, not evidence that training directly on singleton gain will win.
Immediate singleton gain can be zero at every early step of a useful chain.

A future mechanism could let the learner compare its forecasts of
distinctions with later successful decisions, and use disagreements to
test its own reward model. Require a frozen-reward control plus removal
of the delayed feedback on fresh families. This panel is closed.

## Meter and replay

| Family | Live scalar calls | Live actions | Best scalar calls | Best actions |
|---|---:|---:|---:|---:|
| ring5 | 7,539 | 1,047,152 | 6,787 | 536,856 |
| grid7 | 10,529 | 1,884,513 | 10,272 | 1,328,352 |
| layer5 | 12,071 | 2,373,878 | 10,616 | 743,410 |

Both sides bought 132 columns per family. Live made 120 updates per family,
winning rivals zero. Zero tape failures or normalized symbol-control
mismatches. All arms within caps. Offline certification evaluated 499
words and 174 replanning branches with 1,012 additional columns and updates,
46,000 scalar calls and 8,526,492 actions. Whole replay CPU 20.40 seconds,
peak RSS 377,664 KiB, independent verifier CPU 0.60 seconds. These are
replay costs, including controls in the first figure, not acquisition times
or an estimate of production speed. Simulation only.

Run from this directory. The first command compares sealed bytes and the
second reconstructs periods, paths, edit minima, intervention outcomes
and bills. Last block reproduces the post-hoc partition argument.

```sh
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B -W error audit_return_lens.py check
"$py" -B -W error verify_return_lens.py
python3 -B - <<'PY'
import json
from collections import Counter
ceiling = 0
for name in ('ring5', 'grid7', 'layer5'):
    for i, line in enumerate(open('lens_'+name+'.jsonl')):
        rows = json.loads(line)['rows']
        for arm in ('live', 'rotation'):
            row = rows[arm]
            sizes = Counter(zip(*(r['column'] for r in row['out']['history'])))
            bins = Counter(sizes.values())
            if arm == 'live':
                ceiling += bins[1]
            if name == 'ring5' and i == 0:
                print(arm, bins, sum(n*(n-1)//2 for n in sizes.values()), row['d']['wins'])
assert ceiling == 534
PY
```
