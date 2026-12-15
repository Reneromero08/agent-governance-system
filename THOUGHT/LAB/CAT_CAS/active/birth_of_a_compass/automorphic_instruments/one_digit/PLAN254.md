# Study 254. Does the zero-price rule transfer to norm 41?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect254.py --pilots | bash ../compass_cpu.sh observer254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

## Primary falsifiable claim

Run the final [Study 253 switch](switch253.py) unchanged at 41,
direction $5+4i$, on the old 76 numerical Picard levels. Require
both weights within .03 of the independent intervals, in the order
paired with the larger norm-five weight. The target is unfamiliar.
The same finite odd magnitude packets contain its frequencies.
No new levels, angular channels or spectral bands.

The previous switch priced the **original** local sum measurement
and decoded the **full** sum measurement from those same readings.
Preserve that mismatch. Quote raw and conservative prices on the
local row. If the raw price is zero, reuse this pilot, else buy the
conservative tier. Use the full 154-ratio projection only for the
sum row at readout. Test whether this covers all 76 for every allowed
final error on the random pilot, and separately for every allowed
pilot. A concrete failing input defeats a guarantee. An open box
or abstention cannot earn a pass. Retain every failure.

## Controls and accounting

Cross local and full prices with local and full decoders. For both
price models record the raw .030, primary .018, transported .018
and switch policies separately. The reserve .012 remains empirical.
Use [the previous packet](PRECISION253.md), angular order 64, real
parameter 4, 1,535 samples from zero to 767 in half steps and the
same 9.5 ppm pre-centering absolute log error. Simulate fresh SHAKE256
signs under the Study 254 prefix. Use a random pilot and four separate
stress pilots from the positive and negative square and local sum
rows. Never pool packets. Compare the reversed and cyclically shifted
primary outputs as well as the zero-error control. Report 43 and 33
level splits. Hash the gain restoration test.

Charge 1,535 initial samples, plus one new packet for any positive
depth. Tier b halves the cap b times and costs 1,535 b extra bits.
Keep the depth menu 0 to 11. An abstention incurs the pilot cost.
No unpriced rescans. Equal-depth controls use the same perturbation.
Provide the common-depth curve and per-level minimum or bracket for
each decoder. Demand a shared-input failure at the preceding tier
and a whole-cube upper enclosure for each exact positive minimum.

## Independence and reference

Commit the protocol and observer before prices. Seal prices in Git
before obtaining fresh readings, then seal all predictions before
computing the companion answers. The price process accepts one
anonymous centered vector per decision. It receives no ground truth,
label, reference, clean packet, seed or trial class. Recheck the
Study 253 policy on its previously frozen packets as a regression.

For independent even grading use 192-bit Arb as in Study 253, with
the norm-five anchor and square, $5+4i$, and both products of the
target and anchor modulo sign and coordinate exchange. Use (13,6)
for the aligned product and (14,3) for the crossed product. Retain
both reconstructions and their intersection. Any disagreement stops
the grade. No .03 padding of reference uncertainties. Recheck anchor
overlap and the product-sum identity. If an interval needs refinement
keep the first interval and intersect, without repricing.

## Separate analytic question

Quantify an adversarial lower bound for a linear extraction of the
sum line against freely varying nuisance coefficients on the modeled
dictionary. Check whether the same bound also constrains nonlinear
readers in that enlarged class. Price precision in log units and
include the angular response. This diagnostic cannot change the
sealed policies. Free coefficients can violate the Picard recurrence,
so a failure there alone cannot establish impossibility on the archive.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh collect254.py --pilots | bash ../compass_cpu.sh observer254.py --check
hardware dependency: none
