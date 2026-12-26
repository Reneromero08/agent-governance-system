# Can the Compass preserve part of a failed model?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset

This follow-up is motivated by [the first scores](scores.json) after
the choices at `8915f31e` were frozen. On 327 of 352 scrambled paths
the shape diagnostic declared independence. Yet shared counts still
predicted a fresh observation. Give this third law a place in the
family and evaluate it on **new** diagnostic panels. This supplies a
candidate failure mechanism. It does not ask a learner to invent one.

Keep the selected sensor, 12 readings per site, at least 3 hits for a
mark, up to 40 lap pairs. Write R for a reset with shared word, C for
the same reset with independent uniform permutations of the blind marks
on each trial, and I for independent words. C is the old permutation
stress test. Compare the original two-law shape detector against the
following diagnostic on identical potential observations.

* Track H = product of R/C on the observed shapes and K = product
  of C/I. C and R have the same count law. Given counts, C and I
  agree in shape law. Verify both identities and check that H times
  K gives the old R/I odds.
* At every fresh lap pair declare R for H ≥ 200, I for K ≤ 1/200,
  and C when H ≤ 1/200 and K ≥ 200. If R and I fire simultaneously,
  stop undecided. No latching of earlier evidence. If the last
  comparison gives no verdict, abstain. Derive a 1% wrong-declaration
  bound for each specified law, retaining all abstentions.
* Evaluate a fresh blind-shape forecast after a named lap with
  the same failure law. Use the declared model, falling back to I
  if undecided. Also carry all three weights proportional to
  (HK, K, 1) at the same stop and forecast their mixture. Store
  probabilities to 40 fractional bits by rounding R and C down and
  giving the rest to I. Compare expected multiclass Brier loss
  with the marginal forecast, integrating over the new observation.
  Keep the predictive score separate from stopped reading fees.
  The two-law baseline uses its own stopping time and decision.

Use [the existing generator](trials_origin.py) at panels 8 through
15 inclusive, giving eight fresh permutations of all 44 clocks.
No alarm stage in this comparison. Freeze choices, times, weights
and paid path hashes **before** joining with cases. Report every
confusion cell, mean purchased bits and Brier gains for each law.
The main question is whether the new rule preserves positive forecast
gain under C while retaining positive gain under R. Use I to expose
false confidence. No selection or fitting on these panels.

## Next step

carrier: catalytic_tape
geometry: cyclic words and their classes under rotations and reflections
tape-native loop: borrow, shift by pi, extract paid readings, reverse and verify
repro: python3 -B run_origin.py check
hardware dependency: none
