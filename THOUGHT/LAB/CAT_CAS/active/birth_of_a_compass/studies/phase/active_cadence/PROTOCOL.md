# Can an observer detect that its sampling rhythm is blind and choose when to look?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe

Freeze before enumerating costs or scoring policies. Follow the
[step-two ambiguity](../missing_ticks/IDENTIFIABILITY.md) at
`a3896af5` and the [decision-directed probe](../../../../_refactor/DECISION_PROBE.md).
Change time instead of the question. Keep a family of possible clocks.

## Decision and access

Take the uniform law over all binary words of length 22 with eight
high positions. Include the shorter-period words. The first reading
defines position zero in this aligned representation. There is no
external origin. Probe the [earlier sensor](../hidden_phase/README.md)
with first symbol 0 and retain only whether the partner is 1 or 2.
Both are known neighbors in every allowed translation, so a hit has
probability 30/67 on high and 2/67 on low. Replies are conditionally
independent given the word and the sampling times.

The decision is a fresh instance of the earlier one-tick prediction.
At a new independent uniform start with the same pattern, condition
on seeing (0,1) and the next first symbol 0. Buy a ticket costing
one unit that returns eleven including the stake if the next partner
is 1, or decline for zero. If C is the number of high-to-high adjacent
pairs around the whole cycle, the expected net conditional return
of buying is 196(11C−32)/8978. Optimize expected money. Ties decline.
Score the realized sign of the word's expected return separately.
This decision replaces the 20-draw transfer game for this study.

**Prediction before scoring.** Given all eleven even bits with s
high, the remaining highs are uniform among odd positions. The
conditional mean of 11C−32 is −2(s−4)². Thus an observer confined
to even positions can never earn positive expected value, including
with any number of noisy revisits. Odd positions have identical
marginal probabilities at that point but may differ in value for
this decision.

## Noisy experiment

Pay for positions 0,2,...,20 in order. For every one of the 2,048
possible binary histories, permit zero, one or two extra paid probes.
Each extra interval may be any integer from 1 through 22, counted
forward from the last probe. This permits a repeated position after
a full revolution. Count the elapsed ticks separately. The probe
budget is fixed for each comparison. Waiting has no monetary penalty
in the optimization. Break equal scores by shortest next interval,
then shortest following interval, and report how much waiting that
choice uses. The history and earlier probe times and hits are all
the policy can use. Never give it the underlying bits.

Use exact prior and sensor weights. Optimize the terminal decision
on all available information for every schedule. Compare the following.

* Passive stays on the original cadence.
* Fixed names the best interval or pair before the 11 initial
  observations, still using the full record to decide at the end.
* Planned chooses the best interval or pair after the 11 replies.
* Feedback may also choose the second interval after the twelfth
  reply. Search every allowed option at each branch.
* For one extra probe also test the most balanced posterior split
  on the mode at the selected position, over all positions and
  separately over just the unvisited positions. Use the same tie rule.

First ask whether one planned measurement beats the best fixed
measurement and zero. Then ask whether feedback strictly improves
on the best planned pair. Report ties or failures. Count prediction
opportunities, favorable and unfavorable buys, expected net value,
and costs. Check whether separating explanations by their decision
can beat an equally informative measurement. Evaluate all histories,
words and outcomes by integer sums, with an independent verification
of the scores and at least one concrete history.

## Exact-mode cost diagnostic

For a separate benchmark suppose an instrument reveals modes
perfectly. After the same eleven initial positions, count how
many compatible families still disagree on the action. Optimize
the expected and worst additional probes for zero error. Compare
a fully adaptive reader with the best order planned after seeing
the even orbit, allowing both to stop on unanimity. Also include
the simple chronological sweep across the other orbit. Check
exhaustive coverage of the word population and report the cost
to settle the decision separately from the cost of learning the
full clock. Keep these idealized costs separate from noisy profits.

## Next step

carrier: catalytic_tape
geometry: cyclic high sets and the positions reachable at a chosen cadence
tape-native loop: borrow, disturb by pi shifts, extract paid histories, uncompute and verify
repro: python3 -B run_cadence.py check
hardware dependency: none
