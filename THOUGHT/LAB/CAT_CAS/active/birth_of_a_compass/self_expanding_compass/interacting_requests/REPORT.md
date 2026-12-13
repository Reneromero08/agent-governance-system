# Recovering a short rule for nonlinear stopping costs

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks

A three-operation program inferred on 4, 16 and 64 worlds
predicted **3,456 of 3,456** counterfactual prices on the
previous 256 and 1,024 world trees. It chose a cheaper frame
than the original on **166 of 192** fresh nonlinear requests.
The mean savings were small. On the larger tree they were
0.075 purchases per signed case, about 0.043% of the original
cost. Exhaustive traversal over the same finite menu achieved
the same choices with stable ties.

This is a compression and extrapolation pilot. I supplied the
pair hypothesis, perturbation algorithm, expression grammar and
coordinate changes. I had already noticed a possible connection
to the lowest set bit while inspecting earlier trees. The old
trees are known structures. No hidden device reply was used in
selection. The new mechanism has yet to be integrated into the
Compass, deployed or shown to improve a learning cycle.

## What the expressions predict

The [small pilot](PILOT.md) perturbed the requested answers and
observed only aggregate purchase counts. It recovered 1, 5 and
21 pairs at the three development sizes. Marking exactly one
endpoint of a pair adds four signed purchases. For each endpoint
the [synthesis search](infer_rule.py) tried to predict the XOR
difference to its partner. Unpaired inputs receive a zero.

Write a world as w = x + 2^r y. One shortest expression is

```
delta = y & -(x | y)
partner = w ^ delta
```

When the lowest bit present in either coordinate is present in y,
toggle that bit in x. Otherwise leave the world alone. A toggled
bit stays present in y, so applying the rule a second time returns
to the original world. All 16 shortest expressions agreed on
every larger world. Their apparently different forms include
swapping the arguments of commutative operations and replacing
negation by subtraction from zero.

At each larger size take one reference price for the plain
wiring request. For a new binary task h XOR f(w), quote that
price plus four for every predicted pair on which f differs.
An invertible change of coordinates changes which inputs are
compared. The experiment scores the candidate maps with the
[sealed expressions](rule.json) before testing them by independent
tree traversal. It considered the identity, each single addition
of a basis vector to another and one random invertible map.
This is a restricted menu of 14 or 22 entries.

## Counterfactual results

| Worlds | Request family | Correct bills | Cheaper than original | Total purchases saved |
| ---: | --- | ---: | ---: | ---: |
| 256 | AND of two affine parities | 448/448 | 28/32 | 2,112 |
| 256 | XOR of three products | 448/448 | 21/32 | 956 |
| 256 | Random binary table | 448/448 | 31/32 | 924 |
| 1,024 | AND of two affine parities | 704/704 | 29/32 | 10,512 |
| 1,024 | XOR of three products | 704/704 | 25/32 | 2,784 |
| 1,024 | Random binary table | 704/704 | 32/32 | 1,424 |

The original coordinate system was always available. Avoiding a
loss follows from exact pricing on that menu. The chosen frame
beat the seeded random member on 162 of 192 requests. The random
member itself was selected 18 times. These are dependent
counterfactual bills sharing two fixed trees.

| Worlds | Pairs | Reference | Original total | Chosen total | Saved per signed case |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 85 | 22,778 | 2,201,212 | 2,197,220 | 0.0812 |
| 1,024 | 341 | 353,274 | 33,975,036 | 33,960,316 | 0.0749 |

Fitting used 233 distinct small-tree bills, representing 315,934
counterfactual purchases. Expression search tested 535,925
programs. Selection used two larger reference bills. Each scored
frame then required a permutation of all worlds and one comparison
per predicted pair. A competing method could extract the pairs
directly from the tree once. These counts give no evidence for
an overall runtime advantage.

The [Lean check](Interaction.lean) covers reciprocity and two
equivalent expressions at five bits per coordinate. It also
verifies the sign test for a probe given a positive single-pair
cost. FormalGen checked the locked statements using Lean's kernel.
The bit checks use propext and Quot.sound. The sign check uses
propext. The [certificate](proof.json) does not prove the empirical
tree model. The test uncomputes the borrowed register and checks
its restoration. No new sensor acquisition is claimed.

[Development data](pilot.json) at `42fb67d6`,
[search and test design](EXTRAPOLATION.md) at `6c74cc4d`,
[independent evaluator](test_rule.py) at `7678084f`.
[Predictions](prediction.json) include every price.
Run `python -B run.py check` in Lab Python with single-threaded
linear algebra and Lean 4.35.0.

## Next test

The frozen reader still falls back on a nonlinear request. Give
it a new failure and several possible model families. Require it
to choose probes, reject unsuitable explanations, decide whether
an edit is worthwhile, save a reversible change and answer a new
request after restart. Include an altered search tree where this
three-operation rule would mislead it. Compare against extracting
the answer directly from the tree and keep the scored requests
out of fitting.

carrier: catalytic_tape
geometry: differences between costs of hypothetical task assignments on the same unresolved world family
tape-native loop: load only trees from verified packets and uncompute the reversible task transform
repro: python -B run.py check
hardware dependency: none
