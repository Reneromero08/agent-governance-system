# Five questions if you listen, six if you commit in advance

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_questions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choosing informative experiments to recover a measurement partition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic competitive tie and separate preregistered capability verdict for compass-counterfactual/026

**Capability passed. Competitive advantage failed.** On each of 360 fresh
devices the Compass recovered the complete equality partition of L2 in
three to five binary replies. That specifies all 120 pairwise predictions
and how to compare any two population histograms under L2. With five
questions fixed in advance, even hindsight selection and optimal guessing
could recover at most 312 devices. The simple adaptive greedy comparator
compiled exactly the same tree and cost exactly the same.

[Protocol](QUESTIONS_TEST.md) · [Capability criteria](questions_capability.plan.json)
· [Capability result](questions_capability.result.json)
· [Price plan](../../../../_research/gates/compass-counterfactual/026.plan.json)
· [Price decision](../../../../_research/gates/compass-counterfactual/026.result.json)
· [Parent experiment](protocol_closure.md)

## The first question the Compass chose

Think of the four stations as A, B, C and D. An input AB turns on
exactly A and B. The instrument only reports whether two populations
produce different histograms. The first query presented two populations,
each containing two inputs.

    {AB, CD}     versus     {AC, BD}

All four stations occur once on each side. The two histograms agree
exactly when **B and C have the same effect, or A and D have the same
effect** on these devices. The two possible pairings of equal readings
give the two alternatives by cancellation of common summands. The test
asks about two relationships at once without revealing either effect.

* On agreement, eight structures survived. The next query compared
  A alone with B alone.
* On disagreement, seven survived. The next query compared
  {AB, CD} with {AD, BC}.

These questions and branches were selected from archived responses.
We supplied the target of predicting L2, the population menu, a solver
minimizing worst depth then total questions, and the five-bit budget.
No station-copy law, pairing identity or opening question was coded into
the planner. It used only the original joint L2 word in deployment, even
though it could also use the three measurements learned in 025 and four
local words. First-representative tie breaking favored L2 on equivalent
cuts. The result concerns how the learner prepares its inputs and uses
the answers. It gives no evidence that the newer words were necessary.

## One run, two decisions

Each column covers eight cycles of all fifteen station-copy patterns,
on fresh wiring and permutations. The target is the partition itself.
A miss on any pair loses that whole device. The oracle is a ceiling,
not a deployed arm.

| Exact diagnoses within five answers | Ring | Grid | Layer |
|---|---:|---:|---:|
| Adaptive Compass | 120 | 120 | 120 |
| Renamed responses and reversed references | 120 | 120 | 120 |
| Best fixed list with hindsight guesses, upper bound | 104 | 104 | 104 |
| Source-selected fixed list, abstain on ambiguity | 88 | 88 | 88 |
| Greedy adaptive | 120 | 120 | 120 |
| Singleton-only adaptive | 104 | 104 | 104 |
| Direct station comparisons | 104 | 104 | 104 |

All 43,200 implied pair predictions were correct in the live arm.
The 360 devices represent **15 distinct structural types** already seen
in the 025 source archive. The new devices repeated those exact eight-word
partition tables. These are deterministic transfer checks on new physical
maps in the software model, not 360 independent discoveries or a test of
new structural types. A device only exposed split bits to the policy.
Pilots, query timing, trial order and device metadata were unavailable.

## Why question choice is causal here

Each word allowed 120 singleton and 7,140 two-member comparisons.
The 58,080 choices induced only **26 informative binary splits** after
removing constants and identifying complements. Each fixed list partitions
the fifteen targets by their binary transcripts. A decoder can guess at
most one target per transcript. An independent enumeration checked all
65,780 sets of five splits. The maximum was thirteen distinct transcripts
on every cycle. Repeating or dropping questions cannot raise that bound.
Even granting hindsight on the actual devices leaves two unavoidable
errors per cycle. The source-selected fixed list had eleven unambiguous
answers and two ambiguous pairs per cycle. Six fixed comparisons of
the one-hot inputs suffice to identify all fifteen.

**Post-run depth proof.** A four-question binary tree could place at
most eight targets on either side of its root. It must therefore begin
with a 7/8 split. Only three cuts qualify. In each case the eight-target
branch must next split 4/4, and none of the 26 cuts does so. Five
adaptive answers are therefore tight for this menu. The tree used
three answers on 48 devices, four on 264 and five on 48. It averages
four. The [certificate](questions_bound.py) checks the argument on
the sealed cuts, root identity, source geometry and transfer logs.
This lower bound was derived after the run and plays no role in scoring.

## Price and limitations

| Service transactions through completion | Ring | Grid | Layer |
|---|---:|---:|---:|
| Live | 2,568 | 2,665 | 2,577 |
| Greedy | 2,568 | 2,665 | 2,577 |
| Singleton or direct, allowing a sixth answer | 2,592 | 2,689 | 2,601 |

The live and greedy programs are identical including their leaf
predictions. Both spent 6,370 binding pilots and 1,440 questions,
including 528 two-member queries. Each used 72,780 raw letters and
58,832 member evaluations. The required eight-call saving per family
failed. **STOP_LOCAL_TUNING.** Lookahead offered no measured advantage.
The inherited archive cost 14,663 calls in 025. All arms had it and
needed zero new calibration calls. Price counts service calls only.

The record process used 1.670 CPU seconds, including 0.512 seconds
through planning, controls and restoration. Peak RSS was 420,704 KiB.
The restored packet was 2,815 bytes and the transfer log 950,822 bytes.
Verification separately took 0.710 CPU seconds for the independent
checker. No borrowing violations or negative discrepancies. Timings
describe this software process only.

## Evidence

Plan committed at 86d459631 and preflight passed before implementation.
Source frozen at c1aa6ab93. One record, byte-identical replay and separate
verification using explicit cycle lists, histogram keys and transcript
tuples. Both paths share the device generator and parent decoding.
The post-run certificate reads only recorded evidence.

[Planner](questions.py) · [Harness](audit_questions.py) ·
[Checker](verify_questions.py) · [Programs and source](questions_fit.json)
· [Restored tree](protocol_questions.holo) · [Stream](questions_stream.jsonl)
· [Prices](questions_pairs.json)

    python3 -B -W error audit_questions.py check
    python3 -B -W error verify_questions.py
    python3 -B -W error questions_bound.py
