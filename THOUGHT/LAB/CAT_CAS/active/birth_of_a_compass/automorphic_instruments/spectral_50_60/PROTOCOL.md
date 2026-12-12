# Eight primes in the 50 to 60 Maass band

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 eight-prime transfer and fourth-root accuracy at r 50 to 60
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [eight-prime follow-up](../spectral_40_50/README.md#eight-prime-follow-up) obtained full end-to-end coverage on the previous band. Test that budget on all 38 odd level-one forms with published `50 <= r < 60` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). Select by metadata and exclude the earlier panels.

- The wave apparatus receives the published spectral seed and reconstructs the same 257-point waveform by modular collocation. The prime observer receives the leading eight weights through prime 19 and estimates its own spectral parameter. Reuse the two PCG64 streams from seed 538032. Keep the odd reflection fit and search from 8 through 62, two units above the band.
- Match at the inclusive .03 maximum coordinate difference using only the first three ordered roots. Require a sole acceptance in both the wave row and prime column. Count every off-diagonal threshold pair, with or without uniqueness. Freeze the prediction matrix before preparing the reference input.
- Compute the reference in a separate process using the [continuous Mellin calculation](../five_prime_validation/MELLIN_PROTOCOL.md) with 256 tabulated coefficients and the published spectral parameter, two quadrature and scan schedules and the same four published benchmarks. Require agreement on the first four roots within 1e-6. Compare the fourth prime prediction after identification to the independent fourth root at .03. The reference process receives no predictions.
- Full coverage requires 38/38 identities, zero accepted wrong pairs and 38/38 end-to-end fourth predictions. Report the associated nearest-candidate count and the fourth-root score when the true label is supplied as diagnostics. Flag numerical reference failures as missing.

The two observations and reference concern the same odd modular model. The reference is a separate calculation with shared catalogue inputs. Its agreement checks apply to numerical roots.

carrier: catalytic_tape
geometry: low-budget state correspondence and an independent fourth-ordinate check
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B transfer.py evaluate --check
hardware dependency: none
