# Can the Compass construct a coordinate invisible to every old tap?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B invent.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Register before measurement

[Autonomous expansion](../autonomous_expansion/README.md) extended
a time range with a usable sign already supplied. Remove that sign.
Expose an eight-bit packet. Require a learned one-bit measurement
that predicts new pairs, works on previously unseen packets and
transfers directly into the existing switch and time search.

## Paired worlds

Use 96 new setups, seeds 6300000 + 1000*i for i from 0 through 95.
Keep the previous six handles, first disputed input after 6,000 honest
episodes, four-step futures and reversible switch bank. Require the
selected slow axis. Count setup failures as held. Use subset i mod 8,
delay 1 + 4*i + ((i + floor(i/8)) mod 4) and alternating groups of
eight setups with polynomial degree two and three.

In hidden coordinates a packet consists of four shares a and four
context bits b. Its sign is parity(a) XOR g(b). Randomize the tap order,
complements and invertible affine context map. Let g have random terms
below the designated degree, plus b2*b3 for degree two or b1*b2*b3
for degree three. Withhold the 64 packets where b0*b1 = 1. Make a
twin by reversing the sign on precisely that region. A separate stress
world reverses only the 16 packets with all four context bits set.
This last rule has degree four. Calibration observations outside the
region must be identical.

Given the sign, draw a context independently in the allowed region,
choose three fair shares and set the fourth to give the required
parity. Verify by exhaustive census that all projections onto at most
three taps have the same law under both signs in both regions.
The learner gets no sign labels, tap roles, hidden bits, twins,
polynomial degree, task seed or evaluator maps.

## Constructing and challenging a new measurement

1. Buy 16,384 passive pairs of familiar packets on independent
   two-tick blocks of a delay-one world, all switches off. Also
   measure 2,048 pairs as a prefix. Group packets by the sign of the
   leading eigenvector of the symmetric, double-centered transition
   count matrix. Fix polarity at the smallest observed packet. Test
   for at least 320 equal outputs on 512 independent familiar pairs.
   Hold if a needed packet is absent. Run an endpoint-shuffle control
   checked on independent shuffled pairs. Report grouping recovery
   up to one global flip separately from transfer.
2. Generate Boolean monomials on the eight public bits by increasing
   degree, including the constant. Solve over GF(2) for the first
   degree consistent with the learned split. Retain all solutions.
   Report rank, free dimensions, unseen disagreements and a baseline
   that sets free coefficients to zero. Also force a linear fit.
3. Permit eight additional packet contexts. Choose the lowest unseen
   packet that splits the remaining family in half, then repeat until
   unique or out of budget. For each purchase, the simulator can start
   at that packet and return 256 fresh familiar next packets under
   the same calibration dynamics. It never returns the initial sign.
   This conditional access and independent restarts are extra powers.
   Infer the starting class by majority of the learned next classes.
   With r votes for that majority and m = 256, require
   7^r * 3^(m-r) >= 4096 * 5^m. Keep ambiguity on failure. Compare
   the chosen rows with equally many uniformly sampled distinct
   hidden packets by measuring full constraint rank, using 128 random
   sets per setup. Compute rather than assume the remaining freedom
   if one chosen constraint is omitted.
4. Freeze the resulting coordinate before validation. For each of
   the two twins and the degree-four stress world, take 2,048 fresh
   pairs starting uniformly among unseen packets never purchased,
   followed by a familiar packet. Predict equality. Require at least
   two thirds agreement to deploy. Report accuracy against the true
   partition on every held-out packet separately. Score a sealed
   control with independent fair signs. No verification data updates
   a coordinate or selects its orientation.

## Transfer

For both regular twins use a new command stream and the hidden delay
and subset. Context is independently familiar or hidden with equal
probability each tick. Use the previous wide Compass, unchanged, with
prefixes 512, 1024 and 1536 and its independent restarted challenges.
Compare each of the eight original taps on the same discovery records.
Also test the free-zero completion and the pre-encoding sign as an
evaluator ceiling. Charge every challenge to its policy. Only deploy
the learned coordinate on passing the independent check. Report joint
recovery, wrong calls, abstentions and cost. Score predictions at the
accepted delay and at one step on 128 starts of a separate 512-tick
stream. Distinguish predicted sign changes from evaluator task changes.

## Predictions and verification

- Expect at least 90% exact familiar splits at the full budget. Predict
  one unresolved dimension for correct quadratic fits and seven for
  correct cubic fits. With one fewer independent anchor expect ambiguity.
  The paired no-query baseline must average exactly 50% on hidden
  packets for any shared prediction and common orientation.
- Expect at least 85% exact full coordinates across the 192 regular
  devices and at least 80% exact joint transfers. Expect at most 1%
  issued calls per original tap across devices. Expect at least 67%
  fresh task-change accuracy on issued delayed cases.
- Expect at most 5% deployment on the fourth-degree stress, shuffled
  or sealed controls. Record misses and any leakage. No claim that
  the learner invents its primitive operations or creates information
  from identical complete observations.
- Verify masking, ambiguity and the finite challenge arithmetic in
  Lean. Independently check all packet projections, row constraints,
  data splits, restoration, evaluator counts and FormalGen receipts.

## Next step

carrier: catalytic_tape
geometry: a learned partition of packets and the affine family of possible completions
tape-native loop: borrow, toggle, encode, uncompute, restore, verify and forecast
repro: python3 -B invent.py --check
hardware dependency: none
