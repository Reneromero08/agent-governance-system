# Can raw relative phase count the hidden dimension?

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles

Research-Gate: diagnostic transfer of a new analytic consequence after the [main test](PLAN.md). No tuning or additional runs on its panel. No training. A separate proof test, not a proposed cheaper schedule.

For candidate p use t=0.17+2πj/(64 log p), j=0..64. Compare Hₚ with the first three other masks from 17,13,11,7. No named trusted mask. Unwrap the doubled phase of Hₚ/H_q by summing principal increments. A pair casts a vote only if all endpoints and increments are resolved and the total in turns lies strictly within half a turn of a single integer. Require two votes for each p. If no prime bears copies, require seven zeros. Otherwise require six zeros and the positive degree at the exceptional prime. Count every abstention as a failure.

For a clean q the relative response after continuous extension is a degree-d phase ramp when p is exceptional and a constant ramp otherwise, times two local factors divided by their conjugates. Local roots in the unit disk in Satake normalization give a speed bound d+4/(√p−1)+4 log q/((log p)(√q−1)) in units of t log p. With d ≤ 16 it is below 32, preventing aliasing at this spacing. Reference drift over a p period is at most 8 asin(1/√q) < π. Two of the three reference masks are clean. Endpoint zeros can cause abstention. Counterexample to coarse sampling: at five roots of unity, 1+z⁵ and 1+z¹⁰ have identical values.

Separate fresh sources use the level-11 weight-two form with the quartic twist mod 5 of exponent +1. Test all seven possible positions with d=16,3,10,15,7,12,5 in increasing prime order and alternating positive and negative reflection signs starting positive. Use 1+sign·z^d. Include a no-copy control. One shuffled pass, 8 × 7 × 65 × 4 charged complex readings, including overlaps. Time and prime coordinates public. No labels, local coefficients, trusted anchors, weight, completion law or copy recipes sent to the reader. Check arithmetic by the second split and all votes against the known support after sealing. Explicitly preserve any failure. This test returns degree without a sign or a reconstruction.

Carrier: software_orbit
Geometry: infer a reciprocal polynomial from phases and transport to spatial dilations
Tape-native loop: open a committed gas, select a new evaluation, predict the full wave from deleted samples, verify
Repro: bash replay.sh
Hardware dependency: none
