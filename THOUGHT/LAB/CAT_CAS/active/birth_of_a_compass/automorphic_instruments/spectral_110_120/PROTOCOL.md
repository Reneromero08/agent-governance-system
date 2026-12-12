# Fifteen and sixteen primes at spectral parameters 110–120

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fixed-budget transfer and the third-root prediction on a fresh band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical transfer on a finite panel of published odd Maass forms

Freeze the 85 odd level-one Maass forms with $110 \le r < 120$ from the
same pinned release slices used below $r=100$. Use their published coefficients
for both arithmetic input packets and the separate direct Mellin reference.
Use no previous-band forms in the score. [Public release](https://doi.org/10.5281/zenodo.15490636)

Compare the first 15 and 16 primes, through 47 and 53 respectively.
Retain the improved wave reconstructions at 385 and 769 grid points and the
arithmetic integration window of ±144. Extend the arithmetic radius search
ceiling to 122 so the new band lies inside the search interval. Pair using
only the first three roots and the 0.03 maximum-gap cutoff. Accept a pair only
when it is unique in both directions. Seal those decisions and the predicted
fourth roots before scoring them against the independent reference. The
fourth-root cutoff is 0.03. The reference uses the two preceding direct
PARI/GP quadratures and their existing $10^{-6}$ agreement threshold, with
the four published benchmark forms.

The prospective prediction applies whenever a budget finishes exactly one
state short on a wave grid. For the missed state, the third root will be
the only first-three gap above 0.03 on the true pair, and the arithmetic
fourth root will be within 0.03 of the independent reference. Report the
gaps and cutoff crossings on every miss. Evaluate each wave grid separately.
A full pass extends fixed-budget coverage. A shortfall of more than one
does not meet the single-miss premise, and its per-root evidence is still
recorded.

Run with one BLAS thread per worker and the Lab runtime environment.

    python3 -B run_transfer.py capture --source /path/to/release-slices --write
    python3 -B run_transfer.py predict --write
    python3 -B run_transfer.py reference --gp /path/to/gp --write
    python3 -B run_transfer.py evaluate --write
    python3 -B run_transfer.py evaluate --check
