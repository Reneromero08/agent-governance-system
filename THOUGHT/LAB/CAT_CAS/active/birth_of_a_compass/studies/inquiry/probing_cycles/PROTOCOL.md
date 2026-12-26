# Which calibration question should the Compass ask?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

Continue [the directed cycle result](../collective_obstruction/README.md)
at `e8aa90f7`. Take a loopless directed graph on r >= 3 vertices with
no reciprocal arrows. Keep n equal to the first power of two >= 4r.
Freeze the switching placement with just 2f+1 copies on side A and
2f+2 elsewhere. The target is still one family and one private setting.
The goal is to make the deployment transcript identical across
compatible fixed wirings at the same target and faults. Charge extra
reliable calibration bits in the worst case.

## What the planner may see

Give it a shuffled list of the original comparisons and their yes or
no answers, the low names, and the number of families. Interpret a
positive answer as frequency 2 or 8. No generator indices, actual
addresses, identity of the test graph, future answers or witness
tables are available. Reconstruct partners and ambiguities from this
record. Test both choices of side on fresh anonymous instruments.

Compare two calibration menus.

1. Finish omitted comparisons with the original yes or no question.
2. Also permit distinguishing frequency 2 from 8. More generally,
   each question addresses one B,A pair and tests any binary predicate
   of the categories 2, 8 and all other external frequencies pooled.

These are restricted menus. Keep the full binary predicate language
for deployment. Make no optimality claim for calibration on arbitrary
family pairs with arbitrary frequency masks. As a check against that
restriction, test whether a single such unrestricted query could beat
the restricted price on small instances that need two.

## Predictions before the sweep

* For the first menu the worst-case cost is the minimum number of
  arrows to remove to make the graph acyclic, denoted F(G).
* For the second menu it is the minimum of |D| + F(G minus arrows
  internal to D), over subsets D of vertices whose partners are tested.
  A fixed list should match the best adaptive worst-case cost.
* Early stopping or changing the next partner after an answer may still
  reduce average cost. Evaluate under the uniform distribution of
  compatible address permutations before additional questions. Show
  how this distribution is counted and distinguish a constructed
  controller's mean from any claim of average optimality.

## Attempts to falsify

* Sweep all labeled graphs without reciprocal arrows at r = 3 and 4.
  Check rings through 12 and the ordered and quadratic residue cases
  at 7 and 11. Independently check the finite optimization on small
  instances. Include the zero-question control.
* For lower bounds construct actual compatible wirings along a hard
  branch, including evidence of every overlap needed to block an
  arbitrary deployment. A failure to find a policy is insufficient.
* Construct deployments from the public record and acquired bits.
  Use all possible replies, including an overestimate if necessary.
  Replay on restored tape, testing all targets and each single faulty
  copy, including unused ones. Use general arguments for larger fault
  budgets. If there are too many answer strings for direct replay,
  report exactly what was traversed and the argument covering the rest.
* Seek a Lean and FormalGen check of the general deployment step and
  its use of earlier results. Keep the scope of that proof explicit.

carrier: catalytic_tape
geometry: directed cycles, diagnostic questions and the remaining deployment ambiguity
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
