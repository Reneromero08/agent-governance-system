# Study 269. Can different low weights save the same packet?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state

**Question.** Carry all candidate coefficients compatible with one odd Picard wave. Can any two yield the same 92 readings in [Study 267](off267.json) columns 7 and 8 and disagree on the midpoint? First test if even one survives. An empty family rejects an input. It cannot settle a midpoint. Entropy is the boundary. Hold the log magnitudes fixed and change which compatibility conditions can cross that boundary.

## Before computing the new spatial constraints

Use the same 76 spectral seeds. Include at least a closed radius of $10^{-7}$ about each to avoid exact equality to a rounded numerical root. No new spectral levels or bands. Record any uncovered portions of the earlier continuous hull. Keep the common unknown gain, complex variable, order 64 and error $E=9.5\times10^{-6}2^{-27}$.

Release all lower prime weights. Use the earlier conditional normalized Hecke model (real local weights bounded by 2, absolute norm-five contrast at least 0.2). Normalize the spatial coefficient at (2,1) to one. Other orbit coefficients can even vary independently within their divisor bounds. Check the original radius-68 sensor. Also allow the missing gas tail to infinity, with an explicit bound. Separate this growth assumption from that in [268](STUDY268.md).

A genuine odd Picard extension must satisfy spatial inversion, including the zero on the unit hemisphere. This uses shared Fourier data across angles, stronger than a functional equation for one isolated angular series. Impose only necessary equations. Try to predict two or more complex gas values directly by linear combinations of spatial equations. Eliminate gain by comparing magnitude ratios to the recorded log differences. A numerical candidate for a linear combination is a proposal only. Enclose the actual residual including unmodeled terms, spectral uncertainty and rounding. Keep any undecided cases. If two possible waves remain, test whether we can exhibit them or only fail to exclude them.

Controls include the earlier finite witnesses, the archived numerical fits evaluated on the same time grid, and changes to common gain. The solver must use no fit identities, stored coefficients, zeros or proposed midpoint to rule out a packet. The archive comparison is a diagnostic. Neither a fit nor a nonempty relaxation proves existence.

Carrier: catalytic_tape
Geometry: odd spatial inversion and the complex order-64 Dirichlet series
Tape-native loop: borrow packet words, difference them against a shared reference, undo and verify the original digest
Repro: bash ../compass_cpu.sh verify269.py --check
Hardware dependency: none
