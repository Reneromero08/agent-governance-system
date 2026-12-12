# Can two Compass instruments identify the same automorphic state?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

This calibration tests whether finite observations of the same
arithmetic state support the same predictions. Hartnoll and Yang use
odd level-one Maass forms in their semiclassical BKL billiard model.
Take all seven odd forms from the first ten eigenfunctions in the
Booker, Strombergsson and Venkatesh archive. The waves use the archive's
high-precision data. The arithmetic inputs use the six-place 2025
LMFDB release. The evaluation also uses the positive zero ordinates
published by Booker and Then for the four odd forms in their Table 1.

## Separate views

1. The wave instrument receives just 257 samples of a normalized
   real profile for 0 <= u <= 2.5. In the apparatus let y=exp(u).
   The profile is proportional to y times the normal derivative of
   the odd modular wave at x=0. The odd modular reflection implies
   that the profile extends oddly to negative u. Independently
   shuffle form order and reverse or rescale the amplitude by a
   seeded factor. Supply the grid and parity, but no spectral
   parameter, prime coefficients, form names or published zeros.
   Predict the critical zeros with a sine integral by the trapezoid
   rule. Check 129 and 65 nested samples separately.
2. The arithmetic instrument receives the 15 pairs (p,a_p) for the
   primes through 47. Supply the odd level-one functional equation
   and the Hecke recurrence. Reassemble up to 512 Dirichlet
   coefficients from the finite prime set, assigning zero to terms
   with any missing prime. Infer the spectral parameter r by
   minimizing the sum of squared relative differences between the
   directly evaluated real-axis series and its continuation at
   s=2.5,3,3.5. Search r from 8 to 22 by quarters then refine each
   local minimum. Use the lowest residual and break ties by smaller
   r. This route uses a Gaussian-smoothed contour integral of the
   completed Dirichlet series, with no wave quadrature or samples.
   Also run the declared r-given positive control.
3. Each instrument independently scans t from .125 to 36 by .125,
   brackets sign changes and refines the first three roots. The
   mandatory central zero is excluded. Freeze both output lists
   before using a state manifest, the other view or reference zeros.
   A missing root counts as abstention. The methods supply mathematical
   knowledge of their own interface. There is no learned translation,
   pairing, threshold optimization or common training example.

The primary decision accepts a pair if each of its three sorted roots
is within .03 of its counterpart. Pair every wave with every prime
view after freezing and then check the known labels. Predict at least
6/7 correct acceptances and at most one false acceptance among 42
genuine wrong pairs. The independent reference gate checks each root
of each observer to .03 against the first three published positive
ordinates for four preselected forms. Root lists are numerical
predictions, with no assertion of certified zero counts.

## Controls and custody

Use separately permuted rows with seed 294117 and keep both arrays'
form-to-row maps outside the observers. Score a prime-label-only
baseline by all choices tied, independently exact 1/7 per wave.
Shuffle weights across the fixed prime labels with seed 294118.
Also run both controls using the correct spectral parameter but zero
coefficients at n>1 or shuffled weights. Include one-prime and
three-prime arithmetic budgets as a sensitivity check. State matching
spends no reference zero queries. Numerical scales and arithmetic are
charged separately from external sensor samples.

Archive small derived excerpts and their upstream hashes, receipt
hashes of actual local observations, shuffled fitting order, all
distances and predictions, and both sources of numerical error.
Independently compare the two public input releases at their shared
precision. Check doubled quadrature and one direct Bessel evaluation.
The tape interface borrows a byte buffer to carry sampled amplitudes
or coefficients through an XOR write, copy and uncompute, with direct
byte equality and digest checks. This accounts for the simulated
readout only. The special-function evaluation and fitting are ordinary
numerical computations.

## Next step

carrier: catalytic_tape
geometry: shared critical zeros and distinct state partitions
tape-native loop: borrow bytes, encode, copy samples, uncompute, restore and verify
repro: python3 -B run.py --check
hardware dependency: none
