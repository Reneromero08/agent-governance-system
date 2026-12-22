# The Compass learned a pruning rule that failed to transfer

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_search_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a beam priority from failed self-reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim

Research-Gate: diagnostic self-reconstruction improvement and stopped transfer for compass-counterfactual/037

**STOP_LOCAL_TUNING.** The search strategy was sufficient to explain the
failure in these cases. A fixed change to ranking solved all eight transfer
cases in the very same language. The learner independently wrote a better
practice rule and failed all eight. It also lost four old capabilities
on new inputs. No promotion.

[Protocol](SEARCH_RULE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/037.plan.json)
· [Registry](../../../../_research/gates/compass-counterfactual/037.result.json)
· [Price](search_pairs.json) · [Ledger](search_ledger.json)

## What learned from consequences

Each practice problem had a solution by construction. The search received
only examples. Its generated program either reproduced the behavior on
96 hidden rows or failed. Changing which partial programs survived could
therefore reveal a failure of search even without showing the learner
the generating program. The trainer tried 40 generated rules and kept
the original eligible. Whole-task successes dominated the ranking.

| Priority | Practice /20 | Fresh practice /20 | Overlap /4 | Accumulation /4 | Gain /4 | Gap /4 |
|---|---:|---:|---:|---:|---:|---:|
| Original absolute error | 6 | 8 | 0 | 0 | 4 | 4 |
| Learned | 9 | 12 | 0 | 0 | 4 | 0 |
| Misassigned credit | 6 | 10 | 0 | 0 | 4 | 0 |
| Double width | — | — | 0 | 0 | 4 | 4 |
| Smallest or random | — | — | 0 | 0 | 4 | 0 |
| Corner interpolation | — | — | 0 | 0 | 0 | 0 |
| Absolute correlation | — | — | 4 | 4 | 4 | 4 |

On [fresh practice](search_setup.json), cases 5, 6, 16 and 18 were
rescued with no losses. On the [training slate](search_choice.json)
there were four rescues and one loss. The sham shares the evolved
slate. It tests final credit assignment only. There was one random seed
for evolution. No population significance claim follows.

The [winning program](search_choice.json) was `++~v--ucuf` in prefix notation.
It minimizes −v + ((u − c) − u) + f. Here u and v are candidate and
target means on the unit scale, c is their covariance and f is the
fraction of exact byte matches. Within one problem v is fixed, so in
real arithmetic this orders by **f − c**. At fixed covariance it favors
fewer exact matches. Exact whole solutions still exit immediately.
This is a new priority expression inside a supplied search architecture.
I chose pruning as the intervention, provided features, evolution, beam
search and controls. The learner had no exposure macro during practice,
no winning strategy, no transfer feedback and no option to choose a
different subsystem to repair. No NativeEigenCore weight update occurred.

## Why the simple control matters

For nonconstant columns, absolute Pearson correlation with a target
is identical for z and 255 − z. Both have the same standard deviation
and opposite covariance. Their usefulness in a program can differ.
All eight winning transfer programs used a complemented exposure as an
intermediate. Its measured correlation with the target was between
−0.6563 and −0.5531. The verifier reads those terms from the sealed
[programs](search_programs.json) after scoring. In terms of clipped
subtraction D, complement C and exposures u and v, those programs were

* overlap = D(u,C(v))
* accumulation = C(D(C(u),v))

A useful intermediate can move away from the answer while preserving
information a later operation can use. The learned rule lacks this
complement symmetry. Absolute correlation also normalizes scale.
This comparison cannot isolate which property helped or prove every
solution needs a complement. The learned rule produced no transfer
solution, hence no registered discarded-intermediate witness. The control
does not earn the learner credit. A candidate principle for future work
is to distinguish the value of a partial result to a later operation
from its resemblance to the final output.

## Accounting and replay

Practice used 880 solves, 14,702,112 scalar subtractions including rejected
generation and blind execution, and 3,779,790 priority node evaluations
by the candidate-count convention. Each family paid all setup costs.
The learned ten-node rule scored 80,974 and 88,922 candidates on overlap
and accumulation. Total scalar fit charges were 54,548,896 and 58,088,912
versus 7,144,760 and 26,813,832 for correlation. These counts exclude
feature arithmetic and external grading. Every family used 584 calibration
rows plus 1280 for practice where applicable, and 11,114,384 grading rows
including shared controls. The four wirings are correlated. Only random
panels and wiring seeds are fresh. Overlap was a known failure class.

Setup left all deployment limits at 600,000 vectors. The matched and
refunded cuts thus coincide. No failed transfer search reached that cap.
Reversing rows changed no live program. The old arm agreed with pinned
035 fit. The registry's failed correctness flag includes the unmet
capability, witness, retention and matched-removal checks. The initial
census used about 15.1 CPU seconds and 420,704 KiB peak RSS.

Plan commit `350b466a3`, implementation `b48960c74`. After scoring, I
restored a missing grid import in the independent verifier and added
the post-score correlation readout there. The generator, rankings, gate
and sealed outputs stayed fixed. The verifier checked every blind
prediction independently and replay matched all five saved files.

Run from this directory.

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_search_rule.py
../../../../../../.venv-linux/bin/python -B -W error audit_search_rule.py check
```
