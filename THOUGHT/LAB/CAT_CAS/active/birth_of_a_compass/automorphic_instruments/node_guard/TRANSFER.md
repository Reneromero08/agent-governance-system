# Does a change of integration window predict a wrong result?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Freeze before searching 186 <= r < 188. The 184–186 trial got 24/24
independent fourth zeros but only 18/24 at the hidden weight at 47.
After seeing that failure we varied the inverse Mellin window.
On the same 24 inputs, a local refit inside ±192 with doubled density
still got 18. At ±224 the unchanged density gave 24 with worst error
.002651 or less. A change exceeding .01 flagged five of six misses.

## Frozen transfer

* Translate the [registered](PROTOCOL.md) two-grid experiment one
  band, preserving padding, filters, endpoint checks and all rejection
  records. Require ten accepted states. Supply the same twelve rounded
  prime coefficients to the reader. No reference radius or label.
* For every state run the identical 8–188 radius fit and three-column
  solve (narrow). Repeat locally within .01 of that fit with the
  unchanged 1/8 spacing and ±224 window (wide). Keep all rows. A
  density-only control refits on ±192 at spacing 1/16. The warning
  looks only at the absolute difference d between the two raw estimates
  for 47 on narrow and wide.
* Warn when d > .01. Also test the following conditional rule.
  Provisionally allow .003 absolute error in the wide estimate.
  Declare the narrow reading safe if d <= .007, a miss if d > .013,
  or uncertain otherwise. Test the premise and every decision. Report
  abstentions. This is a second calculation using the same data, with
  no claim of computational savings. Agreement can conceal shared bias.
* Calculate and seal all estimates and warnings before scoring. For
  the wide estimate use the same prime-side sine packet, local curvature
  count, triple match and fourth checks. Include a narrow packet to
  distinguish improved weights from improved fourth errors. Seal
  matches before fourth forecasts. Reuse the third wave grid, two
  direct Mellin integrations, 47 extractions and every numerical gate
  in the previous protocol. Keep the same .03 match and .03 and .001
  fourth diagnostics. Use raw weight scores.
* Predict at least 95% joint .01 accuracy for wide on the three
  weights, with lower mean absolute error at 47 than both narrow
  and density-only. Predict at least one narrow miss. Predict the
  simple warning catches at least 80% of narrow 47 misses and has
  false positive rate at most 10% among correct narrow cases. Empty
  denominators leave that prediction untested. Predict the .003
  premise holds on at least 95%, zero wrong definitive decisions
  with at least half of the states decided. Predict all wide finite
  counts close and all wide identities and fourths pass at .03 with
  at least 95% within .001.
* Report the original trial and this new cohort separately. Failed
  predictions remain visible.

carrier: catalytic_tape
geometry: bounded curvature and hidden crossings
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B transfer.py grade --check
hardware dependency: none
