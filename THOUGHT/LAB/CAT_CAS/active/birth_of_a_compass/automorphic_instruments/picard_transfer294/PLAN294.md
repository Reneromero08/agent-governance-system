# Study 294. Fresh spectral transfer across reflection sectors

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes

Research-Gate: diagnostic single prospective test of a fixed arithmetic identity outside the archive

## Question

Can three odd prime amplitudes predict a different parity sector at newly located numerical Picard levels? Does the last comparison of the 36-region rule separate any levels beyond cross signs and magnitude ranks? Predict strict order agreement on every stable level, a strictly finer partition than signs and ranks alone, and agreement of three local split-prime Euler factors. No synthetic gains, remixes, digitization, archive observations or post-hoc parameter sweep.

## One pass

* Search 51.1 ≤ r < 54.1 with the two-height sine locator of [239](../one_digit/scan239.py), radius 24, quadrant order 48, angle 1.32, spacing .026 in the integral. Use a .005 spectral grid with one guard point each side. Refine every interior minimum with Brent and require squared normalized score below 1e-10. No completeness claim.
* Refine independently with [240](../one_digit/levels240.py) at (radius, grid, bits) = (25,58,256) and (28,64,288). Require all residuals, kernel checks and location differences below 1e-8. Preserve every failure. Stop after this band. At least six stable levels for a panel claim. One CPU thread. No threshold adjustment.
* Use W(2+i)=1, the odd amplitudes at 3+2i and 4+i, the three prime squares and (2+i)^3. The split-prime recurrence predicts means m = W(p²)/(2 W(p)), and anchor gap squared from W(a³) + 2 − 3m_a². The six predicted K entries are the anchor gap squared times W(p) W(q). Seal these, chamber, and three local products at s = 2, 0.55, 0.55+i before any even solve. Nonpositive anchor or zero divisor is an explicit failure. [286](../one_digit/STUDY286.md) gives the conventions. No mixture of levels is used.
* Independently invert the even cosine field with no odd coefficient inputs. Only the refined spectral parameter crosses. Use the continuous [290](../one_digit/measure290.py) inversion kernel and grids, bypassing the detector. Radii 26 and 28, orders 49 and 55, height triples (h,1.11h,.63) and (.97h,1.07h,.66) with h = r/(36π). Read the 15 native prime, product and conjugate-product coefficients directly. Require scaled solve residuals and independent coefficient differences below 1e-6. Test each sign and strict rank, maximum absolute mean and K discrepancy below 1e-5, and relative complex error below 1e-5 per local factor. Treat disagreements between resolutions as unresolved. Report every miss.
* Count agreeing chambers and separated pairs under signs alone, signs plus diagonal order, and full order. Also count all nonidentity cyclic pairings and the best fixed label. Draw 9,999 independent real Gaussian directions per level with seed 294, preserving each predicted vector length. This isotropic real eigenvector null preserves rank one and the 36-region geometry. Compare the paired order agreement count and the marginal chamber frequencies separately. This tests a specified direction null, not spectral spacing universality. No inference about the entire infinite L-function or thermodynamic transition.

Carrier: software_orbit
Geometry: odd and even Fourier sectors of the same spectral candidate
Tape-native loop: read the sealed odd predictions and check the input digest after independent even fitting
Repro: bash ../compass_cpu.sh verify294.py --check
Hardware dependency: none
