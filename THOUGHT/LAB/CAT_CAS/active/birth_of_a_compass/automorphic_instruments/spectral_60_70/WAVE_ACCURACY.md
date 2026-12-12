# Extend and verify the wave reconstruction at r 60 to 70

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B accurate_wave.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 end-to-end accuracy with a stabilized ten-prime wave comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The frozen 24-term run reached 31/47 end to end. The [30-term diagnostic](resolution_check.json) reached 44/47. Every ten-prime prediction met .03 on the true label against the independent first three roots and the fourth. Freeze the existing 47 states, [ten-prime predictions](predictions.json), .03 rules and [independent fourth-root references](references.json).

## Wave-only correction

Use the same odd modular geometry and reconstruct from the published spectral seed. Fit a 32-term expansion at strip heights .62 and .70 with 96 positions per height and independently check at .64 and .73. Refine the spectral seed over the original narrow window. Evaluate the imaginary-order Bessel integral on a contour shifted toward pi/2 to reduce cancellation at high r. Use shift parameter 1.50, the same saddle adjustment for large arguments and 640 Gauss-Legendre nodes on [0,7]. The wave stage receives the spectral seeds and the recorded acquisition order. It loads no catalogue coefficients or reference zeros.

Integrate the sampled sine transform on `0 <= u <= 3.75` with 385 points, retaining the original sampling interval through `u = 2.5`. At the old endpoint $2\pi e^{2.5} \simeq 76.5$, the first Bessel argument is near the upper band's turning region. The old domain can truncate substantial wave signal. Record both the old-window and extended-window ordinates from the same reconstruction.

Compute a second wave solve from strip heights .60 and .68 with 128 positions per height, 36 terms, shift parameter 1.47 and 768 Bessel nodes. Sample it on 769 points over the extended window. Compare the two sets of first four roots and their held-out residuals. Scoring uses the first reconstruction fixed above, with the second as a convergence check. Preserve the same sign-crossing window, the .03 three-root identity rule and the independent .03 fourth-root check. Full coverage requires 47 correct unique identities, zero wrong threshold pairs and 47 passing fourth roots after matching.

The reconstruction settings follow wave-only residual and convergence checks. This is a numerical repair on a previously studied band with the original reference estimates held fixed.

carrier: catalytic_tape
geometry: more accurate waveform acquisition with fixed arithmetic identity and fourth-root criteria
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B accurate_wave.py evaluate --check
hardware dependency: none
