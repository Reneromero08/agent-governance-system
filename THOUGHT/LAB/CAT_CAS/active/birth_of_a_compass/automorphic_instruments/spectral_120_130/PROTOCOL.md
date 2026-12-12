# Sixteen-prime transfer at spectral parameters 120–130

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B continue_band.py evaluate --budget 16 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Hold the latest passing prime budget on a fresh odd Maass band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical comparison on published odd Maass forms

Freeze all 96 odd level-one rows with $120 \le r < 130$ in the pinned public
release. Each arithmetic packet is a consecutive prime prefix of its
published Fourier coefficients. The reference uses the published full
coefficient packet and a separate direct computation. [Public release](https://doi.org/10.5281/zenodo.15490636)

Carry forward the 769-point wave reconstruction from the 110–120 band.
Confirm with a separate 48-mode fit at strip heights .58 and .66, 160 sample
positions, contour angle 1.50 with 896 nodes, and 1,537 wave points. Both
reconstructions use the same sampled interval through 3.75. The wave
instruments receive only the published spectral parameter. Compare the wave
roots directly to the independent references after the predictions are sealed.
Report both grids, including any disagreement. Use the finer reconstruction
to assess budget changes if its first three roots agree with the independent
reference within .001 on every state.

Start at sixteen primes and keep the \(\pm144\) arithmetic window. Extend the
radius search ceiling to 132 for the new band. The first three roots pair
uniquely in both directions at the same .03 maximum-gap cutoff. Score the
predicted fourth roots separately at .03 against two continuous Mellin
quadratures in PARI/GP. Use Bessel argument cutoffs 208 and 224 to resolve the
reference tails in the higher band. Require reference convergence within
\(10^{-6}\) and replay the four published zero benchmarks. The arithmetic
window remains \(\pm144\).

For an incomplete pass on the accurate wave reconstruction, record each
failing state and coordinate. Increase the prefix one prime at a time if
a budget misses on the arithmetic side. An arithmetic miss is an out-of-tolerance
root against the independent reference or an incorrect candidate pair between
converged wave readouts and the arithmetic packet. This panel reserves the
first 20 primes for that sequential check. A clean pass ends the comparison.
The earlier third-root prediction failed at 110–120. Root index is a measured
outcome in this run.

    python3 -B continue_band.py capture --source /path/to/release-slices --write
    python3 -B continue_band.py wave --write
    python3 -B continue_band.py predict --budget 16 --write
    python3 -B continue_band.py reference --gp /path/to/gp --write
    python3 -B continue_band.py evaluate --budget 16 --write
    python3 -B continue_band.py evaluate --budget 16 --check
