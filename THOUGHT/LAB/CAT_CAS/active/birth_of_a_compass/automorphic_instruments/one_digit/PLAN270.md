# Study 270. Can we start with a nonempty family?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard

Enter the hypothesis that entropy is the boundary. Carry a family of possible waves. Test what survives erasure. A universal claim about a missing measurement requires a nonempty family.

## Before checking eigenfunctions

Use the first four seeds in [the existing order](sample242.py), each within $10^{-7}$, with the Dirichlet conditions in [De Clerck, Hartnoll and Yang, equations 24, 27–32](https://arxiv.org/pdf/2507.08788#page=8). No new bands. This is a new mathematical test on a previously studied archive. These levels and some finite contrast values were visible before this plan.

1. Propose a finite Fourier–Bessel sum for each seed. Check that its interior norm is bounded below and its trace on the entire curved wall is small enough to imply existence of an actual infinite eigenfunction inside the window. Bound interpolation between nodes. A grid with no continuum argument cannot pass.
2. Separately constrain **every** true odd eigenfunction in each window, using the wave equation and inversion. Seek a bound on its Fourier coefficients that requires neither temperedness nor a postulated first-coefficient floor. Prove nonvanishing before normalizing the $(2,1)$ coefficient to one.
3. Retain only the difference of the two log magnitudes at grid indices 0 and 113 from [269](STUDY269.md). Test the sign alone and coarse intervals of the difference. Hide the actual spectral parameter, waveform, absolute gain, coefficients and remaining readings. Ask for the signs and enclosures of the normalized modes $(3,1)$ and $(3,2)$, norms 10 and 13. Emphasize the former for the one-bit question. Require at least two certified alternatives and both signs in the unobserved family for a nontrivial sign test. Distinguish what a bit reveals from recognizing a unique level.
4. Include an erased input, a common shift, an impossible response, and a deliberately damaged trial. Label any further choice of sensor, subset or question exploratory. A certified model-generated bit is different from an experimental observation.

No inference about a black hole, an individual Euler product, or the rest of the spectrum is licensed by these tests.

Carrier: catalytic_tape
Geometry: Dirichlet boundary defect and compatible projections of the same wave
Tape-native loop: compute contrasts on borrowed words and invert the operation before accepting a verdict
Repro: bash ../compass_cpu.sh verify270.py --check
Hardware dependency: none
