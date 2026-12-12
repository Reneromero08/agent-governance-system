# Ten primes with the extended wave reconstruction at r 70 to 80

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime transfer with stabilized wave acquisition at r 70 to 80
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [extended-wave run](../spectral_60_70/README.md#extended-window-wave-reconstruction) reached 47/47 end to end at .03 with ten prime weights. Test the same acquisition and scoring rules on all 52 odd level-one forms with published `70 <= r < 80` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). Select by metadata and exclude earlier panels.

- Use the fixed [stabilized wave reconstruction](../spectral_60_70/WAVE_ACCURACY.md), with its extended log-radius window through 3.75. The primary 32-term fit uses 385 samples. The confirmation 36-term fit uses 769 samples with different collocation heights and Bessel settings. Both reconstructions receive only the published spectral seed. Compare their first four ordinates independently.
- Give the arithmetic observer only the first ten prime weights through 29. Reuse the previous independent PCG64 streams from seed 538032. Keep the odd reflection fit and use spectral parameter bounds 8 through 82, two units beyond the band.
- Match at the inclusive .03 maximum difference on the first three ordered roots, requiring a sole acceptance in both the wave row and prime column. Count every accepted off-diagonal pair. Seal both wave predictions, the prime predictions and match decisions before extracting the reference packet.
- In a separate invocation compute the [continuous Mellin reference](../five_prime_validation/MELLIN_PROTOCOL.md) with PARI/GP 2.17.3. Reuse the 256 tabulated coefficients, catalogue spectral seed, both quadrature and scan schedules, and four published benchmark rows. Require agreement on the first four ordinates within 1e-6. The reference invocation receives no predictions. Compare the fourth prime ordinate for each independently matched state to its reference at .03.
- Full coverage requires 52 correct unique identities, zero wrong threshold pairs and 52 passing fourth roots after matching. Report results for the primary and confirmation views, true-label arithmetic accuracy and the correct nearest-candidate count. Report missing reference rows explicitly.

The reference is an independent calculation in the same odd modular model using shared rounded catalogue inputs. Agreement across two scans is a numerical check.

carrier: catalytic_tape
geometry: stabilized wave and arithmetic state correspondence with independent fourth-root prediction
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run_band.py evaluate --check
hardware dependency: none
