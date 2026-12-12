# Ten primes in the 60 to 70 Maass band

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime transfer and fourth-root accuracy at r 60 to 70
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [ten-prime follow-up](../spectral_50_60/README.md#ten-prime-follow-up) obtained full end-to-end coverage on the previous band. Test the same budget on all 47 odd level-one forms with published `60 <= r < 70` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). Select by metadata and exclude the earlier panels.

- Use the same modular waveform reconstruction, with 24 terms and 256 Bessel quadrature nodes. The apparatus receives the published spectral seed and produces 257 samples per waveform. The arithmetic observer receives the first ten prime weights through 29. Reuse the two PCG64 streams from seed 538032. Keep the odd reflection fit and search from 8 through 72, two units above the band.
- Match at the inclusive .03 maximum coordinate difference using only the first three ordered roots. Require a sole acceptance in both the wave row and the prime column. Count every accepted off-diagonal pair. Seal the predictions and match matrix before extracting reference inputs.
- Compute the independent reference in a separate invocation using the established [continuous Mellin method](../five_prime_validation/MELLIN_PROTOCOL.md) and PARI/GP 2.17.3. Reuse 256 tabulated coefficients, the published spectral seed, both quadrature and scanning schedules and the four published benchmarks. Require agreement on the first four roots within 1e-6. Apply .03 to the fourth prime ordinate after identification. The reference invocation receives no predictions.
- Full coverage requires 47 correct unique identities, zero wrong threshold pairs and 47 end-to-end fourth matches. Report how often the correct candidate is uniquely nearest and how often the fourth prediction passes if the true identity is supplied. Report wave-to-reference differences as a reconstruction diagnostic. Flag missing reference rows explicitly.

The reference computes numerical crossings using a separate algorithm with catalogue inputs shared by the experiment. The two meshes and published benchmarks check the reference resolution.

carrier: catalytic_tape
geometry: three-root state identification and a separately computed fourth ordinate
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B transfer.py evaluate --check
hardware dependency: none
