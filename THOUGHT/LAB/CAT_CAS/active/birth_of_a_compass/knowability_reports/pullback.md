# The Compass can infer useful constraints before its next measurement

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic structural and shared substitution passes with competitive loss for compass-counterfactual/031

[Plan](PULLBACK_TEST.md) · [Capability](pullback_capability.result.json) · [Competition](../../../../_research/gates/compass-counterfactual/031.result.json) · [Moonshot](REFLEX_TEST.md)

## Decision

STOP_LOCAL_TUNING. Two of six capability tests passed. Conditioning on
earlier reversible motions improved identification over global counts in
every family. Whole-node substitutions preserved decisions everywhere.
The transfer, learning, strict depth and gradient-dependence criteria
failed. No family reached the twelve-identity competitive margin.

| Family | Live | Global counts | Direct geometry | Frozen source | Source restart | Warm restart | Best rival |
|---|---:|---:|---:|---:|---:|---:|---:|
| ring5 | 331 | 311 | 362 | 366 | 366 | 362 | 366 |
| grid7 | 417 | 378 | 369 | 327 | 327 | 413 | 413 |
| layer5 | 495 | 431 | 422 | 414 | 414 | 498 | 498 |

The live policy identified 1,243 of 1,668 workers. Against the
marginal-only stream it gained 20, 39 and 64. Both streams got the same
sensor access and learning rule. They accumulated their own evidence
and weights starting with source training. This is a contrast between
whole strategies. It cannot attribute 123 identifications to any single
constraint or to neural training alone.

Within-device learning after restarting from the original warm packet
got 1,273. Restarting instead from the new source got 1,107. That
transfer difference was +4, -86 and -84 by family. Live beat the stronger
of direct geometry and frozen source on grid and layer only. Direct
geometry alone got 1,153. The old fixed pair learner got 656, with a
different grammar. No cross-gate score comparison or population forecast.

## What the learner does

Take a previous binary experiment w. Move by a, run w, then undo a.
This conjugated loop has the same return period at x that w has at a(x).
When Compass buys that test it learns an equation about the unobserved
motion. The reverse equation is available too. Overlapping equations
partition the workers into groups whose images are known as sets.
The next test can inherit an exact yes count in each group, even while
the identities of the yes workers remain unknown.

The policy treats observational ties as provisional equivalences. It
chooses a program, records its count prediction before acquisition,
challenges the ties and adds the resulting equation when applicable.
NativeEigenCore trains on the difference between the observed fraction
of split blocks and the forecast. Only weights carry across devices.
The measurement history and updated weights round-trip through .holo
after each learned trial. The grammar, derivation of count constraints,
uniform mixing approximation and update rule were supplied. Compass
chose the sequence and filled in the actual constraints on each device.
The [Lean checks](Pullback.lean) through FormalGen cover the period,
permutation count and shared branch identities. The uniform mixing
forecast remains a hypothesis, even when all count equations are exact.

Across the fresh live runs, 284 of 348 edits were transports. Of those,
217 used more than one group. All 1,666 selected group totals checked
against the hidden actions. Of 9,639 candidate occurrences considered at
purchased steps, 41 were excluded by zero forecast. Across all edits
307 split a current tie. No label, motion map, raw return period or
worker-specific shortcut entered proposal selection.

## Interchangeability before knowing the answer

[030](appeal.md) could find alternatives after looking at a specific
worker. Here the substitute is chosen on the full remaining worker set.
The two questions must induce identical binary partitions. An inverted
encoding is decoded before feeding the answer back to the chooser.
The verifier checked the same decision for everyone with the same
observable history. It independently reconstructed both paths.

| Family | Nonconstant shortened nodes | Replaced replies including constants | Original actions saved |
|---|---:|---:|---:|
| ring5 | 27 | 288 | 29,101 |
| grid7 | 50 | 428 | 24,995 |
| layer5 | 65 | 812 | 80,540 |

The 142 nodes are distinct within their machine. The 1,528 replaced
replies include repeated visits and constant questions. Replaying the
original decisions would cost 134,636 additional permutation actions
on the same live banks. This excludes proposal overhead and says
nothing about elapsed speed. The option to substitute was common to
all 027 arms. See also [Primon 287](../../../../_refactor/handoffs/PRIMONSWARM-20261222001738.md)
on individual substitutes and jointly compulsory tests.

## Why depth collapsed

Maximum registered strict depth was one on 29 machines and zero on
seven. Of 258 candidate links, 18 lost the child's distinction under
operand removal. One of those also lost it on suppressing the parent's
SGD step (grid7 machine 11). None passed both minimum-distance tests.
No chain credit. The decoder got 1,243 of 1,253 uniquely identifiable
workers in the live banks.

**Post-hoc bound.** A third discovery in a strict chain
would require a witness whose minimum edit distance is at least three.
Such a chain has three nodes and two parent-child edges.
Compute the partition induced by all 57 raw words through two edits
including the root, before the learner's pruning. Independent reductions
and cycle decompositions agree. These words were used only for a
[certificate](pullback_ceiling.py), never supplied to the learner.

| Family | All pairs | Still tied after the full two-edit language | Machines with any such pair | Such pairs ever split by live |
|---|---:|---:|---:|---:|
| ring5 | 7,140 | 4 | 2 | 4 |
| grid7 | 14,112 | 0 | 0 | 0 |
| layer5 | 17,820 | 3 | 2 | 2 |

Only seven of 39,072 pairs remained. None was a registered first
witness. The all-family depth-three test was impossible on this panel,
since grid had no eligible pair even for an ideal policy. This design
error leaves the frozen loss intact. It does not explain away the lack
of a strict second step.

The distinction is between a short program for each pair and one
affordable bank that works for all of them. The certificate uses 57
programs while the policy gets at most eleven. A future gate should
derive the availability of deep witnesses before sampling and test
whether Compass can find a shared experiment for a whole family of
unresolved obligations. Do not extend this panel or award depth for
post-hoc pairs.

## Cost and replay

| Family | Live columns / updates | Live scalar / actions | Best scalar / actions |
|---|---|---|---|
| ring5 | 210 / 190 | 10,805 / 1,721,439 | 10,760 / 1,671,725 |
| grid7 | 215 / 195 | 14,070 / 2,722,730 | 10,111 / 2,358,871 |
| layer5 | 214 / 194 | 15,281 / 2,774,905 | 11,451 / 2,133,289 |

Each using arm pays its source again per family. Live source alone used
85 columns, 77 updates, 2,203 proposals at purchased steps, 3,971 reads
and 477,830 actions. Source and fresh live together made 425 native
updates. The 336 offline forks used 1,967 columns and updates, 90,787
reads and 20,089,044 actions. Shortest tests evaluated 665 words. The
separate ceiling audit checked 2,052. Whole census including controls
41.46 CPU seconds, peak 424,792 KiB. Byte replay 38.02 CPU seconds.
Independent verification 3.03 CPU seconds. No cap, tape or complement
failure. One census. Simulation only.

Run from this directory.

```sh
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B -W error audit_pullback.py check
"$py" -B -W error verify_pullback.py
"$py" -B -W error pullback_ceiling.py
```
