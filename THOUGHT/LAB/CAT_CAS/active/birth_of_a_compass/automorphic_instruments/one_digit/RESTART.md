# Does the reader need another digit or a different spectral fit?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [188–190 run](PROTOCOL.md) had a fit near 9.53 for a state
near 189.08. The wide calculation only searched .01 on either
side of the narrow estimate. The resulting squared reflection
defect exceeded 1e-6 even after that calculation. A global ±224
search recovered the high parameter from the same public packet
after scoring. This event motivated the following test.

## Frozen before the 190–192 search

1. Translate the 188–190 two-grid scan by two with identical
   geometry, conditioning, padding, admission tests, seed handling
   and rejection ledger. Require at least ten candidates. Keep the
   same third-wave and direct two-integral comparisons through 47.
   Include all states in the denominators. Check both grids' digits.
2. Keep the twelve six-place inputs and both windows. Extend the
   search ceiling to 192 for everyone, with lower bound 8. Generate
   the unmodified baseline including its local ±224 correction. If
   its **wide** defect exceeds 1e-6, search the full range at ±224
   and refine locally within .01 of that new anchor. Retain the
   lower wide defect, retaining the original on a tie. Count each
   restart and report every remaining violation. No reference radius,
   label, grade, hidden coefficient or measured zero in this decision.
3. Compare these costs. The baseline buys nothing. The second
   method can restart on the baseline inputs but buys no new
   precision. Two more methods may restart and buy one of ten
   replies on exactly one coordinate, either 2 or the refit choice
   at the repaired anchor. Save requests before revealing any
   digits. Recompute the full procedure from the modified packet.
   Include unchanged estimates and charge all attempts, even if
   a calculation is shared. Record the full cost of 24 local
   sensitivity probes per adaptive decision. The comparison asks
   about extra input information. It makes no CPU saving claim.
4. Save all estimates and first three roots before reciprocal
   matching. Seal matches before the held-out fourth. Reuse the
   [same thresholds and certificate audit](PROTOCOL.md) including
   the handling of a certified empty interval as a missed state.
   Report unresolved counts. No restriction to true high states
   during search, no restart based on an answer.
5. Predict at least one original error at 47 above .01, and
   that every such miss triggers the restart condition. Predict
   a smaller mean squared error at 47 with restarts than without
   them, and recovery of all three weights to .01, all identities
   and all fourths to .001 by restarts alone. Report errors caused
   by restarts. Predict a smaller mean squared error from the
   adaptive digit than from both buying no digit with restarts
   and refining only 2 with restarts. Predict at least 95% accuracy
   to .003 at 47 and all weights within .01, all identities and all
   fourths within .001 using the adaptive digit. Empty tests remain
   untested and ties give no evidence of superiority. Report paired
   wins, ties, losses and maximum errors.

A separate replay on 188–190 keeps the already purchased digits
fixed and applies the restart after purchase. It is a diagnostic
only. The new panel ranks its coordinates after the restart.

carrier: catalytic_tape
geometry: sensitivity after estimating the spectral parameter
tape-native loop: borrow, restore, refine one of twelve weights, match three zeros, verify the fourth
repro: python3 -B score190.py --check
hardware dependency: none
