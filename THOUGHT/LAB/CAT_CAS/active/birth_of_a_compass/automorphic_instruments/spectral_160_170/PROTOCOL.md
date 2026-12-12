# Test the revised matching rule and selective purchases on 160–170

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate_band.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer reciprocal matching and distinguish ambiguity from missing data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: validation within a known family of odd modular forms

## Predictions before opening the band

Reserve every odd level-one state in $160\le r<170$ in the same
[pinned release](https://doi.org/10.5281/zenodo.15490636). Use the
[prior exploratory reciprocal-nearest rule](../spectral_150_160/ambiguity.py)
without changes. Each must be the other's unique closest triple within .03
in maximum coordinate distance. Neither the fourth prediction nor any
reference enters a purchase or matching decision.

Primary prediction: the previous adaptive observer plus reciprocal matching
will give correct identity and independent fourth-root agreement within
.03 on every state. Compare on the identical readings to the earlier
unique-row and unique-column threshold test. Report extra candidates within
.03 even when every selected pairing is correct. An improvement requires
more end-to-end successes than the old rule. If there are no relevant
ambiguities, perfect scores alone cannot establish a benefit.

Also test a second observer. Start with the fixed ten-prime, width-8
readout. Reinterpret the first-three distances using reciprocal matching.
For unpaired arithmetic columns alone, request the next prefix from
11, 13 and 16. Recompute the whole match after each simultaneous purchase.
Previously matched columns can become unmatched. Stop when complete or
no unpaired column can advance. Refuse remaining unresolved cases,
making no claim of exact symmetry from a plateau. Predict full success
using fewer than 11 coefficients per state. Report which apparent rescues
survive independent scoring and compare with fixed 9, 10, 11, 13 and 16
using the same fit and width. Recheck the purchase path after hiding all
unused prefixes. Compare with 2,000 permutations of final allocations
using seed 538071. These are two separate tests. A successful secondary
policy cannot rescue a failed primary prediction.

## Instruments and controls

Reuse the 150–160 adaptive observer with only the fit ceiling raised to
172. Keep the .004 first-three decision threshold, independent reflection
checks, ±192 and ±48 windows, 1/32 scan and .03 scoring limits. Repeat
the adaptive calculation with every unrequested suffix absent. The fixed
prefixes use the same fallback fit and always attempt width 8. Hold the
release labels and spectral seeds away from the arithmetic reader. Give
the matcher separately permuted anonymous panels. Freeze decisions before
opening the direct zeros or scoring true IDs.

The previous wave error reached .000708 against a .001 gate. Increase
the independent wave reconstruction to 60 terms, 192 positions, angle
1.50, 1,088 nodes and 2,049 points through 3.75. Compute direct Mellin
zeros twice with PARI/GP 2.17.3 (192 and 208 bits, Gauss orders 104
and 120, caps 38 and 42, cuts 264 and 288, scans 1/40 and 1/48).
Require agreement within 1e-6 on all four roots and on the four published
controls. Require all wave triples within .001 of the direct reference.
Keep results separate if a numerical gate fails. No substitution of direct
zeros for wave data. Record every failure and abstention.

carrier: catalytic_tape
geometry: reciprocal distances on the first three low roots
tape-native loop: reveal arithmetic prefixes, restore, reinterpret, buy or abstain
repro: python3 -B evaluate_band.py score --check
hardware dependency: none
