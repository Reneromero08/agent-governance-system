# Can the Compass tell which question strategy will protect more possibilities?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule

The two strategies in [the earlier replay](AFTER.md) covered different
histories. The [prospective rule](PICK_PLAN.md) was to simulate both
four-question continuations after Reader 23 stops. Use the learned
score by default. Switch only if direct conflict guarantees an answer
for all remaining small targets and the learned strategy does not.
Both strategies retain the full two-error family for decisions.

The rule and evaluation were committed as 1debc83f1 before seeing
the 384 new panels. Each panel had one schedule. The selector took
its decision before the first follow-up bit. For each panel, both
alternatives were also measured on the same device. The selector's
entire continuation, decision and meter receipt agreed with its
chosen alternative in every case. The separate grader enumerated
the possible worlds and every future reply for both strategies.

| Strategy | Guaranteed histories | Actual correct | Wrong | Open | Extra readings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned score | 118 | 233 | 0 | 151 | 1,243 |
| Direct conflict | 123 | 165 | 0 | 219 | 1,302 |
| Select before buying | 127 | 234 | 0 | 150 | 1,244 |

Each arm also paid 4,084 original readings. A guarantee means
that **every** compatible singleton or pair, on **every** allowed
path after that observed history, gets the correct answer. A
history can fail that test even when the actual panel is solved.
Larger possible sets can force a refusal. They can also be correctly
identified. The true support of 96 of the panels has size three.

The selector covered the union by construction. The empirical
question was whether both strategies had exclusive coverage on new
panels. They did. Of the 127 covered histories, 114 were shared,
four required the learned strategy among these two options and nine
required direct conflict. All nine switches were made from the
observed prefix without seeing the future response. Only one
switch added a correct answer. The other eight would have been
right anyway. The new answer was ten-name panel 18116028 after
two early inversions.

| Size | Learned guarantees | Direct guarantees | Selected guarantees | Correct selected |
| --- | ---: | ---: | ---: | ---: |
| 8 | 34 | 32 | 34 | 59 |
| 9 | 25 | 29 | 29 | 56 |
| 10 | 27 | 30 | 30 | 62 |
| 11 | 32 | 32 | 34 | 57 |

| Schedule, 96 panels each | Learned correct | Direct correct | Selected correct | Selected guarantees |
| --- | ---: | ---: | ---: | ---: |
| Clean | 73 | 3 | 73 | 3 |
| One early | 73 | 71 | 73 | 64 |
| Two early | 32 | 33 | 33 | 21 |
| Two scattered | 55 | 58 | 55 | 39 |

Scheduled positions after the final observation have no effect on
that run. Versus the direct strategy, the selector gained 82 actual
answers, lost 13 and tied on 289 panels. Versus the learned strategy
it gained one, lost none and tied on 383. This sample does not
support a substantial observed-accuracy advantage over the learned
score. The effect is stronger on conditional guarantees. The
selector simulated both strategies, scoring 384,436 and 359,557
distinct splits. It has no demonstrated compute advantage.

Run `python -B fresh_continuation.py check` to regenerate the
[receipt](selection.holo). This is transfer within existing sensor
laws. The extension to two errors, continuation strategies and
switch criterion were supplied. The Compass calculated which
specific histories called for a change. It did not learn the
selection procedure itself.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inquiry_again.py check
hardware dependency: none
