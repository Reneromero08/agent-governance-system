# Sixteen-prime transfer at spectral parameters 100–110

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 sixteen-prime transfer at r 100 to 110
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite panel with recovered Fourier inputs

## Panel

The May 2025 public release skips odd level-one forms between $r=99.579069$
and $r=110.170115$. Its three previously authenticated slices contain all
2,202 level-one release rows, including 67 even rows and zero odd rows in
$100 \le r < 110$. [Public release](https://doi.org/10.5281/zenodo.15490636)

David Lowry-Duda published the missing spectral parameters alongside the even
ones. The 148 parameters in the band contain one unique match, within half a unit in the
release's sixth decimal place, for each of the 67 published even rows. The
remaining 81 parameters define the odd panel. State IDs are band-local
ordinals. The odd modularity and Hecke residuals provide numerical checks of the
parity assignment. Coverage is measured against the maintainer's list.
[Published spectral parameters](https://groups.google.com/g/lmfdb-support/c/2bmWPS-Jp4E)

## Observation and scoring

- Wave observations use both unchanged improved reconstructions, with 385
  and 769 grid points, an acquisition order independent of the arithmetic view,
  and the existing sign and scale transport.
- The arithmetic view uses the first sixteen primes, through 53. The
  coefficients are recovered by projecting each Hecke action onto a separate
  automorphy fit with heights 0.70 and 0.77. Eight fixed controls from the
  90–100 band check the recovered weights against published Fourier inputs.
  The reflection line uses the ±144 window with step 1/8, and its
  radius search has upper bound 112.
- The first three roots establish identity using the existing 0.03
  maximum-ordinate cutoff and unique row-and-column pairing. The predicted
  fourth root has its own 0.03 cutoff against the independently computed
  fourth root. Predictions and pairings are frozen before comparison.
- For the reference, a separate discrete sine projection solves for Fourier
  coefficients at heights 0.58 and 0.65, using only the external spectral
  parameter. PARI/GP integrates that expansion directly, using its own
  Bessel implementation and two quadratures. The Bessel argument cutoffs 192
  and 208 give room for tail convergence. The arithmetic integration window
  remains ±144. Agreement within 10⁻⁶ for all four roots is
  required, and the reference procedure also checks four published zero
  benchmarks and eight previous-band controls. This reference shares
  the published spectral parameter and modularity with the other views.
  Its Fourier coefficients, numerical integration, and roots are computed
  separately from the arithmetic prediction and the two wave readouts.

Run the stages with a disk-backed Lab Scratch environment and one BLAS thread
per worker.

```bash
python3 -B experiment.py recover --write
python3 -B experiment.py predict --write
python3 -B experiment.py reference --gp /path/to/gp --write
python3 -B experiment.py evaluate --write
python3 -B experiment.py evaluate --check
```

## Result

Both wave grids matched all 81 states at the 0.03 cutoff, with zero incorrect
candidate pairs. All 81 predicted fourth roots were within the cutoff on
both grids. The worst first-three gap was 0.018795251, and the worst fourth
root error was 0.012355966627. The two direct reference quadratures agreed
within $1.29\times10^{-10}$ across the panel.

[Per-state scores](results.json)
