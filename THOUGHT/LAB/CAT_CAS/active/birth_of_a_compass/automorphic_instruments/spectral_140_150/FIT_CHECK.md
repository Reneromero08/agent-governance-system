# Exploratory check for agreement around a bad shared fit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B calibrated.py truncated --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the shared fit before treating agreement as evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: secondary design after observing arithmetic diagnostics

The original policy and predictions are frozen at 16119574 and 840f2646.
Before looking at wave matches or direct zeros, eight of its final fitted
radii fell outside the cohort interval, including one near 16.64. The
two Gaussian estimates share the same inferred radius. Their agreement
cannot detect every common error.

This second policy is exploratory on the same band. It was designed with
that diagnostic in view and gets no per-state target, band membership
test, reference, other stream or answer key. Reuse the original protocol
and change the following one part of the measurement.

- Test the fitted reflection defect at the original log coordinates and
  at interleaved half steps. Keep the fit if both are at most 1e-6, a
  round tolerance near the upper end of the previous 130–140 calibration.
- Otherwise refit on nine log coordinates from −.08 to .08 rather than
  −.32 to .32 and check interleaved points again. Narrower coordinates
  keep the sampled heights closer to one. With few primes the lowest
  sampled heights can make omitted Fourier terms important. This changes
  the reflection sample positions. The integration window remains ±192.
- If both fits fail, ask for the next prefix without computing zeros.
  Otherwise apply the same first-three .004 choice of widths, prefix
  schedule, stopping and refusal rules. Freeze predictions and repeat
  with every unread suffix removed. Score at .03 with the original wave
  and fourth-root checks. Report failures and extra fit calls.
- For comparison, run fixed prefixes 9, 10 and 11 with the same fallback
  fit and all three widths. Always report the best available calculation
  (second fit when invoked) in these fixed controls, even if its defect
  would have caused an adaptive refusal.

The hypothesis is that testing the shared fit will reduce mistaken stops.
The original policy keeps its own score. A successful repair here still
requires a fresh band for confirmation.

carrier: catalytic_tape
geometry: test odd reflection away from the fitted points
tape-native loop: borrow requested weights, restore, check, refit or ask
repro: python3 -B calibrated.py truncated --check
hardware dependency: none
