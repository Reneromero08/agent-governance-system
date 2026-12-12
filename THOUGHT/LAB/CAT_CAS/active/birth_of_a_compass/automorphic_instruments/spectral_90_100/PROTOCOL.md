# Fourteen primes and the wider arithmetic window at r 90 to 100

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fourteen-prime transfer with stabilized waves and wider arithmetic integration at r 90 to 100
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [previous fourteen-prime run](../spectral_80_90/README.md#fourteen-prime-follow-up) reached 62/62 end to end with stabilized wave reconstructions and the ±144 inverse Mellin window. Test the same instrument on all 69 published odd level-one forms with `90 <= r < 100` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). Select by metadata and exclude earlier panels.

- Reuse both fixed [stabilized wave reconstructions](../spectral_60_70/WAVE_ACCURACY.md) through log-radius 3.75. The 32-term view uses 385 samples. The 36-term confirmation uses 769 samples, distinct collocation heights and its own Bessel settings. Both reconstructions receive the published spectral seed alone.
- Give the arithmetic observer only the first fourteen prime weights through 43. Use the same inverse Mellin window from -144 to 144 at spacing 1/8 for the odd reflection fit. Search for the spectral parameter from 8 through 102, two units above the band. Reuse the critical-line root evaluator and the acquisition streams from seed 538032.
- Match at the inclusive .03 maximum difference across the first three ordered roots, with sole acceptance in both the wave row and prime column. Count all accepted off-diagonal pairs. Seal both wave views, the prime predictions and the matching matrices before extracting the reference packet.
- Compute the [continuous Mellin reference](../five_prime_validation/MELLIN_PROTOCOL.md) in a separate invocation with PARI/GP 2.17.3. Reuse 256 tabulated coefficients, the published spectral seed, both quadrature and scan schedules, and the four published benchmarks. Require agreement on the first four roots within 1e-6. Compare the fourth prime ordinate for each matched state with its independent reference at .03. Record missing reference estimates explicitly.
- Full coverage requires 69 correct unique identities, zero wrong threshold pairs and 69 passing fourth roots after matching. Report both wave grids, the true-label fourth score, and the intended nearest-candidate count.

The independent reference computes numerical crossings in the same odd modular model, using the catalogue inputs described above.

carrier: catalytic_tape
geometry: stabilized wave identity and an independently computed fourth ordinate
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run_band.py evaluate --check
hardware dependency: none
