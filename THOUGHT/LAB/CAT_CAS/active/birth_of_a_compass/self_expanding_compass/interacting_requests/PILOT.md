# Can a reader infer interactions in its own stopping costs?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B pilot_effects.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks

The [previous reader](../learning_when_to_stop/REPORT.md) could
price linear requests. On the larger nonlinear controls its
coordinate choice lost to random. For this development pilot, use
the earlier reader's stopping rule and abstract trees only. No
scored deployment or nonlinear control enters fitting.

A task asks for the wiring toggled on a subset of worlds S. Return
only the total diagnostic purchases across both wirings of every
world. Can the reader reconstruct which choices of S increase the
bill? Its [inference routine](pilot_effects.py) sees just the
number of worlds and an integer price function. It tries a
supplied model in which each world interacts with at most one
other. I had already seen pairs when auditing the previous tree.

Additive effects fail. At sixteen worlds the empty and full tasks
both cost 138. Summing individual effects would put the full task
40 purchases higher. For a matched pair the price rises when
exactly one endpoint is marked. Changing one endpoint increases
the cost if the other is unmarked and decreases it otherwise.
The reader halves the remaining partner candidates on each
test, then checks the proposed pair together. It rejects effects
incompatible with those signs or magnitudes.

| Worlds | Distinct bills | Recovered pairs | Unused tasks checked | Counterfactual purchases in fitting |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 7 | 1 | 9 | 106 |
| 16 | 31 | 5 | 65,505 | 4,358 |
| 64 | 195 | 21 | 4,096 | 311,470 |

All prices matched. The first two sizes exhaust every binary
task including the fitting bills. The third uses a fixed fresh
sample. Separately the structural audit inspected every internal
node after the model was fixed. A node containing both wirings
of a world must buy. Every other internal node in these three
trees contains two different worlds under the same wiring. It
buys exactly when their tasks differ. Constant parents have only
constant descendants. This accounts for every term and proves
the fitted formula on these particular trees for arbitrary S.

The negative control first reveals the wiring then successively
reads digits of the world index. The model declined all three
control trees on a diagnostic that changed the bill by less than
the singleton magnitude. Passing the sampled tests alone would
not license an arbitrary unknown cost function. The audit provides
the complete check on these finite examples.

[Evidence](pilot.json) includes ordered probes, their receipts,
model and rejection witnesses. Reproduce using Lab Python with
single-threaded linear algebra and Lean 4.35.0. The pilot computes
counterfactual costs on a reversible register. It performs no new
physical menu deployment, weight update or promotion. Next, learn
a compact mechanism from these interacting pairs and try to
predict and improve unseen nonlinear tasks before measuring them.

carrier: catalytic_tape
geometry: differences between costs of hypothetical task assignments on the same unresolved world family
tape-native loop: compute counterfactual sums and reverse a borrowed parity register with a hash check
repro: python -B pilot_effects.py check
hardware dependency: none
