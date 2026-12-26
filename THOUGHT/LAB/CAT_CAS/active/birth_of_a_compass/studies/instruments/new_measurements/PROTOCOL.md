# When should the Compass build another measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This calibration resolves a decision about the sufficiency of an instrument.
Freeze the design before measurement. The [previous result](../shared_world/README.md)
gave the observers prime 59. Here the constructor gets the current panel,
a capacity limit, the public drift model, an optional bound and paid local
comparisons. It sees no equations, shift, hidden labels, seed, trial family,
oracle for correct answers or list of next primes.

## Question and information

For a primitive positive sum (a,b,a+b), the second preparation has added
D copies of a to both other terms. D is a fixed nonnegative integer. The
task is to detect a nonzero shift, certify zero **only** under a valid
public bound, or abstain. Equal values still allow separate synchronized
registers. No judgment of physical identity is requested.

Start by measuring every supplied prime. Each observer independently
uses the established paired walk on shuffled commands. Its only reply
to a pulse sequence is one divisibility bit on the changed second term
or total. If both observers fail to find a hit over a full command sweep,
the width is unusable. This relies on complete command permutations,
coprimality of the original terms, exact readings and stable copies.
A usable width m yields root agreement exactly when m divides D.
Confirm every claimed discrepancy by a fresh purchase on both sides
at the first observer's root, each in its own recovered labels.

## Construction

Track the least common multiple L of usable agreeing widths. On agreement,
0 and L are indistinguishable candidate shifts. When a bound H is supplied
and L > H, conclude zero. On a mismatch stop. Otherwise present the witness
and try to construct a measurement separating it. Exclude multiples of
known unusable widths. Never infer that the actual shift equals L.

Compare four policies at maximum width 97. Charge all calibrations and
confirmations, with four credits per pulse. Report the old-panel and
additional costs separately. Repeat observations in full for accounting
even when memoized. No advance knowledge of actual pulse cost.

* Sealed has only the original bits and their logical combinations.
* Next buys successive primes greater than the largest original one.
* Cascade can chain the existing detectors. A successful stage passes
  its exact quotient internally to the next. Return only the final hit.
  Enumerate nondecreasing words of old stage widths with product at most
  the limit. Test candidate programs on the witness. Choose the smallest
  separating product. This is an added physical operation.
* Open also allows a single counter of any integer width 2 through the
  limit. Prefer an old-stage program at equal width. The search needs
  no test for primality. Both search policies can replan after every
  purchase. Reusing the output bits alone grants no quotient access.

The object to minimize is the width at which a distinction first becomes
available. Also report first-purchase success, purchases to decision and
actual pulse costs. Compare at the same width ceiling and at one extra
purchase. Preserve failures and distinguish an unavailable sensor from
agreement. Do not count an abstention as a correct classification.

## Matched trials

* Use all twelve original rows. Let P be the product of primes through 53.
  Test D=kP for all k from 0 through 127 under the same bound 127P.
  The policy only gets the bound. Include the original P and 59P as named
  comparisons. Test whether the open search resolves every bounded trial
  and whether a quotient cascade alone distinguishes P and 59P on all
  twelve rows. Compare with Next even if it wins on some metrics.
* On each row separately run unbounded 0, 1, P, 59P, lcm(2..53),
  lcm(2..97), and zero with bound 1. Check that 0 and lcm(2..97)
  induce identical purchased transcripts within each policy. Test if the
  open search constructs 59 when the smaller widths have all been hidden.
* Transfer unchanged to prime panels through 7, 13, 23 and 31 on sums
  (a,2a+1,3a+1) for a in {2,3,6,30,210}. For each panel use the same
  seven cases, replacing 53 by the endpoint, P by the panel product,
  and 59 by the next prime. Preserve widths with no usable old detector.

Use independent Random streams seeded 811001 and 811002, drawing one
permutation per source row and width in ascending order. Reuse these
settings across matched shifts and policies. Borrow and restore input
packets through the same Lab tape. Replay policies from only purchased
comparisons. Independently audit progress and the minimal reachable
separating width using the hidden shift after decisions are locked.
Verify the core divisibility and stopping claims in Lean. Treat all
numbers as simulation evidence in this explicitly supplied model.

carrier: catalytic_tape
geometry: shifted primitive sums, calibrated roots and exact division stages
tape-native loop: borrow, disturb, extract, restore, construct, calibrate, replay
repro: python3 -B experiment.py --check
hardware dependency: none
