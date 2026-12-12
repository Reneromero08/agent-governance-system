# Six and seven primes in the next spectral band

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 six- and seven-prime transfer on the next Maass spectral band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [previous sweep](../five_prime_validation/README.md#budget-sweep-on-the-same-band) gave 20/22 end-to-end successes with six primes and 22/22 with seven. Test whether seven still gets every state on the complete band of odd level-one forms with published `40 <= r < 50` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). There are 30 states. Select by metadata before predicting. Previous panels stop below 40.

- Apply the same modular collocation wave generation and sampled sine transform as before. The wave generator uses the published spectral seed and receives zero catalogue coefficients. Use the same 257 observations per waveform and the same signed-scale randomization. Retain the held-out reconstruction diagnostic.
- Give the arithmetic observer first six or first seven prime weights through 13 or 17, respectively. Reuse the odd reflection fit and critical-line evaluator. Keep its lower search bound at 8 and extend the upper bound to 52, two units beyond the band as in the previous run. It fits its own spectral parameter. Reuse the prior independent PCG64 streams from seed 538032 for wave and prime acquisition.
- Scan the first four positive crossings on the same grid over [.125,36]. Match using only the first three ordered ordinates with an inclusive .03 maximum difference. Require a sole acceptance in the wave row and prime column. Count all off-diagonal threshold acceptances before this uniqueness check. Record an abstention where the rule gives no unique identity. Seal both budgets' predictions and match matrices before computing references.
- In a separate invocation, compute the first four reference ordinates using the established [continuous Mellin method](../five_prime_validation/MELLIN_PROTOCOL.md) with PARI/GP 2.17.3. Keep both quadrature schedules, two scan meshes, 256-coefficient input packet, catalogue spectral parameter, agreement tolerance and published benchmark gate. The reference process receives no predictions. Only then compare the prime's fourth ordinate to the independent fourth for the identified state, at .03. Record numerical reference failures explicitly. Also report the fourth error with true labels supplied for scoring as a diagnostic.
- Full coverage means all 30 identities are correct with zero off-diagonal threshold acceptances, and all 30 fourth predictions pass after matching. Report the condition for both budgets. Give first-three distances and fourth errors for misses, and maximum and median fourth errors.

Both instruments concern the odd modular model. The reference uses a separate analytic implementation and a larger published coefficient packet. It shares the catalogue with the prime weights and with the wave's spectral seed. The two scans and the old benchmarks provide numerical checks on the reference; an analytic zero count is a separate question.

carrier: catalytic_tape
geometry: low-budget matching and independent fourth-root prediction on a new band
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run.py evaluate --check
hardware dependency: none
