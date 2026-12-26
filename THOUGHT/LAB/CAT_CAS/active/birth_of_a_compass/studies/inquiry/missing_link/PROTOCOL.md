# Which missing relation should the Compass pay to test?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset

Register before calculating policy values. The [parent](../hidden_order/README.md)
at `63ab136c` supplied one true link for free. This time there is no
disclosure. The controller carries the entire compatible family. It
can ask about any proposed pair, pay for a noisy answer, and choose
what to ask next. This is a new measurement channel. It is an
assumption about access, not an inference from the two-tick data.

## Fixed access

Take the two identified eleven-cycles A and B. Assign the uniform
prior to their 22 compatible one-tick graphs. Independently, a
uniform eight-subset of the 22 positions is high. Keep the original
one-unit ticket paying eleven on a repeat at a fresh one-tick
prediction. In a given word and graph its expected net is
196(11C−32)/8978 for C high-to-high adjacencies. Declining earns
zero. Begin after one noisy reading at each A control. Evaluate all
2,048 initial records with their exact probabilities. These eleven
readings are common sunk costs.

Each further purchase can be either of two binary questions.

* A **reading** at any of 22 positions hits with probability 30/67
  on high and 2/67 on low. The underlying bit is never shown.
* A **link test** on any one of the 121 cross pairs asks whether
  those controls are one-tick neighbors. The binary answer is flipped
  with probability q, independently on each test. Same-loop pairs
  are known nonedges. No neighbor is named by the instrument.

Repeat purchases are allowed. Answers are conditionally independent
given the word and graph. The task is to maximize expected money
after additional observation fees. There is no waiting penalty.
The controller can decline to observe, stop before using the budget,
or use all of it. Tie at zero declines the ticket. Stop on a tie
between querying and stopping. Use a fixed public order for ties
among queries. Count a failed or unused reply as paid if requested.
Use exact integer or rational scores. Any simulator access to true
words or graphs belongs in integration and checking only.

## Comparisons and predictions

1. Prove or refute that any number of questions of one kind alone
   has zero gross decision value after the initial record, and any
   profitable strategy with two questions must mix them. This would
   make a policy requiring positive immediate gain stop without buying
   a question. Test whether the mixed value is strictly positive.
2. With two questions and no fees, compare a uniformly random cross
   pair paired with a reading of an independent B position, a fixed
   link test A0–B0 with a reading at B0, the best such fixed pair
   chosen before the initial record over all possible endpoint offsets,
   the best pair planned after the record, reading first with feedback,
   and testing a link first with feedback. Optimize ticket decoding in
   every case. Test q in {0, 1/20, 1/10, 1/4, 1/2}. Every proposed link
   has the same initial probability of a positive answer. Check whether
   questions tied on information about the order differ in payoff.
   The [ASK-01 comparison](../../../../_refactor/DECISION_PROBE.md)
   motivates the distinction. Look for an exact local choice rule.
3. The primary priced comparison uses q = 1/10 and a fee of 1/10,000
   units per purchase, with a cap of **three**. Optimize all legal
   feedback trees including stopping. Compare with caps zero, one,
   two and the best plan fixed after the initial record, allowing that
   plan to choose its length in advance from zero through three.
   Compare the two possible first instrument types. Report the actual
   mean additional cost and how often a strategy spends all three,
   including cases with a negative result or no benefit from feedback.
   Also report fees 0, 1/100,000, 1/2,000, 1/1,000 and 1/100 as sensitivity
   checks. Do not infer a physical price from these decision units.
4. Check the legal candidate orders against the 32 full-budget
   two-loop fits of the parent. Use independent counting for the
   finite search or its sufficient statistics. Reprice selected trees
   from actual branches, verify stopping and compare to optimized
   values. Explicitly distinguish the graph learned previously, the
   intervention supplied here and the choices recovered by the solver.

## Next step

carrier: catalytic_tape
geometry: linked eleven-cycles and the family of compatible one-step orders
tape-native loop: borrow, shift by pi, extract paid histories, reverse and verify
repro: python3 -B run_link.py check
hardware dependency: none
