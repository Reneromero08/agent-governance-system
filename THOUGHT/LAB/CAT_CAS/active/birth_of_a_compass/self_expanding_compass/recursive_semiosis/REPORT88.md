# Reader 88 | When a failed explanation becomes a new experiment

FRAME: bridge
CONSTRUCTION INPUTS: anonymous aligned restart docks and final lamp readings
VERIFICATION INPUTS: simulator edges, new 48-switch histories and repair outcomes
CARRIER: catalytic_tape
REPRO: python3 -B run88.py check && python3 -B audit88.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive measurement and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic lamp machines, no hardware or general intelligence claim

Research-Gate: diagnostic mixed missed the frozen margin

[Plan](../../../../../_research/gates/compass-semiosis/011.plan.json) · [Result](../../../../../_research/gates/compass-semiosis/011.result.json) · [Paired scores](pairs88.json) · [Queries and commands](traces88.json)

One registered trial. Stop local tuning. On 32 machines per panel each arm
had up to 820 reset readings and 8,400 training switch presses per machine.
Every request supplied a start dock, 48 unseen presses and a desired lamp
value. No intermediate readings. Up to 19 more presses to repair.
The two panels share a shuffled forward cycle. The second switch does
nothing on rings and permutes docks on mixed machines. Four lamps are lit.

| Arm | Ring hits / 2048 | Mixed hits / 2048 | Training presses ring / mixed |
|---|---:|---:|---:|
| Recursive split | 2048 | 2048 | 85680 / 44440 |
| Breadth first | 977 | 1990 | 94720 / 94720 |
| Random frontier | 1002 | 1906 | 128200 / 125860 |
| Newly dark | 977 | 1067 | 6720 / 5080 |
| Newly lit | 1657 | 1342 | 74320 / 37320 |
| Single switches | 977 | 1067 | 1280 / 1280 |

Versus the strongest panel rivals, 391 and 58 gains, zero harms. Both
needed 103. The recursive arm used 14560 / 15080 training readings and
3733 / 1708 terminal presses, versus 13480 / 26240 and 3838 / 1696 for
those rivals. Each arm also incurs 98304 forced presses per panel and 2048
final checks. Verification, including reversed docks, is offline. The shared
decoder stores up to 820 binary entries plus words, graph and search queue.
No wall-time or memory advantage claimed. Fixed finite counts only.

## A witness

On ring 880000 docks 1 and 9 (zero based) were dark and agreed after
either switch. The test 0 had separated docks 0 and 4, licensing 00.
Now 1 stayed dark and 9 lit. This invalidates every deterministic predictor
of that response using only the previous readings. The new column becomes
a predicate and licenses 000 and 100. Deepest split lengths were 16 and 4.
Reversing dock order changed zero candidate commands. The independent audit
regenerated all six arms' outcomes. All 64 learned partitions were singletons.

## What makes stopping sound

A word is a function from dock to final lamp. Keep the empty word and
each column that splits a current class. A rejected column is a function
of the retained signature, and remains so after refinement. At queue
exhaustion every retained w has been measured after each initial action a.
Thus equal signatures imply equal readings of aw for every retained w.
If every successor has a dock, this says the successors have equal
signatures. Induct on future words, starting with the current lamp.
Conversely any split is itself a finite distinguishing experiment.
This is deterministic state partition refinement. With n docks and two
actions at most 1 + 2n columns suffice since each split adds a class.
A budget cutoff alone gives no closure guarantee.

The audit also exercises four docks collapsing to two parity classes.
Remove complete restart coverage and two dark starts can agree after both
single switches yet diverge on 00 via hidden successors. The queue empties
prematurely. That is a concrete failure of the stopping rule outside its domain.

## Scope

This standalone Compass reader uses the switch setting from Reader 78.
We supplied the grammar, equality test, FIFO expansion, reset access and
shortest-path decoder. The learner picked the actual predicates from data.
The decoder guesses the lexicographically first compatible successor when
information is partial. Breadth on rings issued only empty repairs, so
these results also reflect decoder behavior under ambiguity. No optimality
over other decoders follows. No new primitive, self-written learning rule,
or end-to-end Eigen / FormalGen / .holo integration was tested.
