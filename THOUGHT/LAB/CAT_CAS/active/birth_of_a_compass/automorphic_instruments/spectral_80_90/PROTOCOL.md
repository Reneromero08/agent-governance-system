# Twelve primes and the wider arithmetic window at r 80 to 90

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 twelve-prime transfer with stabilized waves and wider arithmetic integration at r 80 to 90
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [previous twelve-prime run](../spectral_70_80/README.md#twelve-prime-follow-up) gave 52/52 with stabilized wave reconstructions and the wider inverse Mellin window. Test that instrument on all 62 odd level-one forms with published `80 <= r < 90` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). Select by metadata and exclude earlier panels.

- Reuse the fixed [stabilized wave reconstruction](../spectral_60_70/WAVE_ACCURACY.md) through log-radius 3.75. The primary 32-term fit uses 385 samples. The confirmation 36-term fit uses 769 samples, distinct collocation heights and its own Bessel settings. Both reconstructions receive the published spectral seed alone. Compare their first four roots.
- Give the arithmetic observer only the first twelve prime weights through 37. Use inverse Mellin ordinates from -144 to 144 at spacing 1/8 for the odd reflection fit, as in the previous run. Search for the spectral parameter from 8 through 92, two units above the band. The separate critical-line evaluator and the acquisition streams from seed 538032 stay fixed.
- Match at the inclusive .03 maximum difference across the first three ordered roots, requiring the sole acceptance in both the wave row and the prime column. Count all off-diagonal threshold pairs. Seal both wave views, the prime predictions and the match matrices before extracting the reference packet.
- In a separate invocation compute the [continuous Mellin reference](../five_prime_validation/MELLIN_PROTOCOL.md) with PARI/GP 2.17.3. Reuse the 256-coefficient input, the published spectral seed, the two quadrature and scan schedules, and the four published benchmarks. Require agreement on the first four roots within 1e-6. The reference invocation receives no predictions. Compare the fourth prime ordinate for each independently matched state to its reference at .03.
- Full coverage requires 62 correct unique identities, zero wrong threshold pairs and 62 passing fourth roots after matching. Report both wave grids, the true-label fourth score and the intended nearest-candidate count. Flag any reference rows without usable estimates.

The independent roots are numerical crossings in the same odd modular model. The reference and the two instruments share rounded catalogue inputs as specified above.

carrier: catalytic_tape
geometry: stabilized wave identification and an independently computed fourth ordinate
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run_band.py evaluate --check
hardware dependency: none
