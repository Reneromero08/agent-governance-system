# Detecting an impossible solution before asking for another digit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Frozen before the search on 192–194

Use the [188–190 protocol](PROTOCOL.md) with the same two grids,
translated by four. Record every numerical minimum and rejection.
At least ten accepted candidates required. Keep the 12 six-place
readings with prime labels through 37, nested ten-way replies,
two-grid precision audit and blind prediction order. Do not
restrict the search to high states. Fit from 8 up to 194. Use
the same catalytic borrow, disturbance and restoration checks.

The [190–192 replay](t190_hecke.json) suggests checking the
classical Hecke bound on the raw output. This is the first
prospective test. Define H when any predicted weight y for
p = 41, 43 or 47 satisfies p y² > (p+1)². Record separately
whether the violation survives replacing |y| by max(0, |y|−.01).
Define D when the ±224 local squared defect exceeds 1e−6.
Use the unbuffered H for decisions.

1. Original uses the ±192 full search with ±224 local correction.
   Residual repeats the [previous rule](RESTART.md) on D and
   retains the lower wide defect. Always-wide performs the full
   ±224 search and local correction from scratch on every packet.
   Its output uses no narrow estimate.
2. Joint starts with original. On D or H try the full wide fit.
   Prefer an admissible solution over an inadmissible one, then
   prefer lower defect. Keep original on ties. If still H,
   abstain on identity and count failure. Carry original,
   residual and always-wide raw outputs as controls, including
   any physically impossible estimates. Clip only in wave synthesis.
3. Use joint before choosing either one digit at 2 or one by
   the 24 local refits. Choose before receiving any replies.
   Rank at the selected anchor with the same tie rule as before.
   Repeat joint from scratch on each revised packet. Require
   abstention on any remaining H. Charge both searches if
   attempted, count full narrow and full wide separately, plus
   refit probes and replies. Shared computation is charged to
   each method. No wall-time advantage is presumed.
4. Freeze choices, then release digits, then fix predictions
   and first triples. Match by reciprocal uniqueness at .03 on
   all pairs in each arm. Seal matches before releasing fourths.
   Reuse both PARI/GP quadratures through 47, third-wave grid,
   finite count certificates and reference validity checks.
   Log any incomplete signatures and retain them as misses on
   the missing tasks. Allow no deletion of hard states.

## Falsifiable predictions

* Predict joint detects all original raw .01 misses on any of
  the three weights. Report false alarms and the two separate
  detectors. If no H-only case appears, its added value over
  residual remains untested. If H alone adds a case, predict
  at least one more end-to-end success than residual.
* Predict joint gets every state end to end (all three weights
  within .01, correct match at .03 and fourth within .001)
  and matches or exceeds always-wide with fewer wide searches.
  Also compare the total number of full searches. Count every
  abstention as a failure. No advantage claim for a tie.
* Predict both buyers achieve at least 95% within .003 at 47
  and preserve every joint end-to-end success. Predict always
  buying 2 has lower mean squared error at 47 than refitting.
  Include paired counts, median and worst errors, changes in
  decisions and all mismatches. Do not score absence of a test
  as evidence for a claim.

carrier: catalytic_tape
geometry: feasibility of a prime prediction before wave synthesis
tape-native loop: borrow, restore, refine one of twelve weights, match three zeros, verify the fourth
repro: python3 -B score192.py --check
hardware dependency: none
