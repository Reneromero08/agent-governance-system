# Why the original search already covers the most rules

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B frontier.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors

**The Compass learned where to spend a fixed observation budget.**
The [three-round result](REPORT.md) was strong on the biased populations.
With all 384 rules equally likely, the original reader already meets
the exact ceiling of **99/384 = 25.78125%**. This retrospective
calculation explains why both statements can hold at once.

## Draw the hypotheses as edges

Fix the two calibration cues. Put 64 possible probes for the first
cue on the left and 64 for the second cue on the right. A possible
rule joins the two probes it predicts. Every vertex has six incident
edges. For each rotation exactly one translation makes that probe
correct. No two edges have both ends in common. The two cues differ
in one bit, so the XOR of the two correct probes identifies where
the rotation sent that bit. Either probe then determines the translation.

A miss removes the edges incident to the chosen vertex. A first hit
leaves at most six edges. To get both confirmations, each remaining
purchase can confirm **at most one** of those edges on the other side.

Fix the reader's internal random choices and both signs independently
of the rule. Until the first hit, every observation is zero. Thus every
rule successfully recovered by the reader belongs to one of at most
20 groups, classified by the purchase number of its first hit.
A hit at purchase t leaves 20−t purchases. Its group can contain at
most min(6, 20−t) successes. The bound is

```text
purchase          1 through 14      15   16   17   18   19   20
max successes       14 × 6           5    4    3    2    1    0
total               84 + 15 = 99
```

Averaging over random choices and signs preserves the upper bound.
The original equal-weight reader asks about one side in numerical
order until a hit. On the other side it tests distinct remaining
answers, attaining the bound for every cue pair. This proof depends
on the probe language, two required hits and the 20-purchase limit.
It does not bound other observation models. In particular, 384 here
is **six rotations times 64 translations**. This is a different
construction from four signed permutation ports.

## Change one assumption at a time

The [enumerator](frontier.py) evaluated all 384 possible ordered cue
pairs against all 384 rules for each frozen method. It matched the
previously sealed successes and purchase counts for all deterministic
methods. These are finite counterfactuals on the learned checkpoints.
They are not additional independent training runs. Under the designed
law each rotation has integer weight 1 except the favored one with
weight 19. For a favored translation class of size s, each member
has weight s+448 and each other translation has weight s. These
weights account for the overlap of the uniform and biased draws.

| Distribution over rules | Round 1 | Round 2 | Round 3 |
| --- | ---: | ---: | ---: |
| All rules, original uniform reader | 25.78% | 25.78% | 25.78% |
| All rules, equal probabilities, edited | 24.59% | 25.51% | 25.63% |
| All rules, designed probabilities, edited | 88.13% | 86.04% | 83.41% |
| Unfamiliar rules, equal probabilities, edited | 21.72% | 21.78% | 23.11% |
| Unfamiliar rules, designed probabilities, edited | **53.78%** | **48.23%** | **41.09%** |
| Unfamiliar rules, designed probabilities, empirical table | 26.90% | 23.06% | 18.59% |

Unfamiliar excludes every rule recovered by any training or validation
arm up through that round. This leaves 362, 331 and 304 possibilities.
The reader receives no notice of the exclusion. The uniform reader's
success rate averaged over cue pairs remains 25.78% under all four
distributions. See [exact fractions and budget curves](frontier.json).

The last two rows show what generalizes. The learned grouping puts
more mass on **unseen** rules that share the current population's
structure. Simply remembering which full rules worked misses much of
that regularity. The effect disappears under uniform sampling. A
direct calculation reproduces the learned grouping exactly.

Two supplementary controls in the data have an `_exclude` suffix.
They are explicitly told that a previously solved rule cannot recur
and are only relevant for the unfamiliar-rule comparison. This extra
knowledge was absent from the blind trial.

FormalGen and [Lean](Capacity.lean) verified the bound on the sum
conditional on the two per-group inequalities. The edge argument above
and exhaustive checks establish those hypotheses for this setting.
The Lean kernel did not verify the simulator or the search algorithm.

To test a larger boundary here, the reader would have to construct a
different observation that can distinguish more survivors per unit
cost. A changed order alone cannot beat the equal-probability limit.
Compare with a reader that can relearn from scratch and charge both
for all measurements used to construct the new instrument.

carrier: catalytic_tape
geometry: 384 possible rules connecting two sets of 64 probes
tape-native loop: replay the verified paired observations and audit compatible hypotheses
repro: python -B frontier.py check
hardware dependency: none
