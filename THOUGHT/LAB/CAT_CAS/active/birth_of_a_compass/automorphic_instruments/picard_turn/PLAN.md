# Which part of the 45 degree turn belongs to the wave?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise

Research-Gate: diagnostic transfer of a previously committed prediction. No optimization. One occupied Picard window. One fixed pass plus replay, single numerical thread. Retain failures and inconclusive enclosures. No new band or sensor tuning.

[Prior forecast](../anonymous_return/PICARD.md). At w=4.5+iT with T frozen at 64.45547594040859 expect a +45 degree correction to the specified interpolator, on the positive wave measured at angular order four. Test the stronger claim that the same correction survives at order eight, while its phase near T=12 stays near zero. Additional heights 0 and center plus or minus 1 and 1/2 measure the shape. Freeze a two-degree central tolerance with a nonzero certificate and exclusion of the zero-phase rival. Require interval consistency at every height. At a broad interval report the failed resolution even if it includes the answer.

Independently calculate the right gas by Gaussian Euler product and the reflected value by spatial Mellin integration divided by a direct integral of one scaled Bessel kernel. No gamma ratios, predicted phases, opposite gas readings or functional equation in the value generation. Use spatial inversion below log height -1/10 and Fourier evaluation above, including a strip of negative heights. The spatial transformation is supplied, so this cannot independently establish automorphy. Use separate normalizations and project even modes from odd where possible. Common spectrum and shared upstream data. Count radial-only reconstruction as the strong alternative. If it agrees, the 45 degree turn itself does not identify the arithmetic wave.

Control by reversing the Gaussian prime orientation in the gas only. Test the residual after dividing out both radial integrals for both the matched and reversed gas. The noncircular comparison is completed spatial data against a directly measured right series, not two copies of the gamma quotient. No independent arithmetic sensitivity claim unless reversing orientation excludes agreement. Give bounds covering every omitted term. Use step 1/80 on log height [-4,4] and [-32,4] for standalone kernels. Use primes of norm at most 484, bounding all others.

Carrier: software_orbit
Geometry: the two spectral edges of a radial Mellin transform and a phase test for the remaining wave
Tape-native loop: integrate spatial and radial signals, read the Euler product, seal observations and compare normalized phases
Repro: bash replay.sh
Hardware dependency: none
