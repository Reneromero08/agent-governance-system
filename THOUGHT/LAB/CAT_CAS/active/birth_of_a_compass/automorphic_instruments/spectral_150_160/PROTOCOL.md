# Transfer the reflection check to 150–160

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer_check.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 confirm an adaptive fit check on fresh states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: validation of a tuned policy on one new panel

After the original 105/112 and exploratory 112/112 in the
[previous band](../spectral_140_150/FIT_CHECK.md), test the second policy
on all 122 odd level-one forms from 150 to 160 in the same
[pinned release](https://doi.org/10.5281/zenodo.15490636). Predict complete
coverage with zero wrong pairs using fewer than 11 prime coefficients per
state on average. Retain every failure and refusal. Test the separate
claim that it beats fixed prefixes on coefficients for full coverage.

Keep the .004 threshold between first-three estimates, widths 4, 6, 8,
prefixes 9, 10, 11, 13, 16, the 1e-6 reflection check, ±.32 and ±.08
sample extents, ±192 reflection integration, ±48 root quadrature and
1/32 sign scan. Extend the fit ceiling from 152 to 162 to include the new
band. The fit starts at 8 as before. No band-membership check. Recheck
the policy on truncated streams. Compare to always taking width 8 at
each prefix with the same fit procedure and to 2,000 random permutations
of the policy's final budgets with width 8 (seed 538051). Compare the
same unshuffled budgets at width 8 to isolate the effect of choosing
a width. Count arithmetic costs separately.

Use the previous 48-mode 1,537-point wave fit. Seal first-three pairings
at .03 with unique rows and columns before opening reference roots. Keep
the .03 fourth-root criterion and direct PARI/GP check. Increase the two
reference rules for the higher band to 176 and 192 bits, quadrature
orders 96 and 112, caps 36 and 40, Bessel cuts 248 and 272 and scan
divisors 40 and 48. Require agreement on all four zeros within 1e-6,
the four earlier published controls within 1e-6, and first-three wave
errors below .001 throughout for a clean interpretation. No further
policy changes on this band.

carrier: catalytic_tape
geometry: first-three identification and independent fourth-root prediction
tape-native loop: reveal, restore, test symmetry, decide whether to buy more
repro: python3 -B transfer_check.py score --check
hardware dependency: none
