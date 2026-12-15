# Study 251. What survives in the odd wave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh curiosity251.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose which prime invariants to measure on odd waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimate unordered prime coefficients under unknown gain

[Study 230](PICARD230.md) recovered the weights after reconstructing a
branch. Its single-product decoder failed on pure odd magnitudes. The
six test levels in that study are outside this panel. [Study 250](SWARM250.md)
asks how to challenge a proposed law. Here we test whether a representation
that broke one law supports a different one. We supply the Gaussian Hecke
recurrence, the split prime, the log-frequency representation and a small
list of symmetric powers. We do not supply a moment decoder or any reference
coefficients to the learner.

## Freeze before observations

Use all 76 saved seeds in sample242.seeds(), with the first 43 and later
33 reported separately. No scan. These numerical candidates and prior
experiments are familiar. Only the new observations, forecasts and grading
are prospective within this archive. A direct sine solve and radius-68
sum over the full disk yield log magnitudes on the odd sector. Center
the log packets. The magnitude reader gets no phase, gain, fitted modes,
seed, level number, reconstructed branch or even-sector data.

1. In curiosity251.py fit the first three formal log coefficients of the
   local split-prime series to affine functions of one symmetric power
   from degrees 1 through 3 on ten artificial pairs. Search angular
   indices 4 through 24 by fours. Select by sensitivity and strength of
   the leading sine. Project the ramified weight and the first two
   moments with a taper and explicit cancellation of neighboring
   frequencies. Select the smallest menu length meeting the declared
   response and leakage proxies. This geometry check already selected
   n = 24 and 768 integer times before any new wave was rendered.
2. Freeze sigma 5 first. A second pass at 4 is permitted only when the
   first conditional radius exceeds .03 or is undefined. Count one
   magnitude per time and pass, separate from offline rendering. Precompute
   both arms for reproducible counterfactuals. On each pass allow 9.5 ppm
   additive log error propagated by the absolute row sums, plus .0005 per
   recovered coordinate for residual leakage. The latter is an assumption
   to challenge in grading. An invalid or too-wide final estimate abstains.
3. Score clean and two deterministic perturbations of opposite sign along
   the second moment row. Also score raw first-pass central estimates,
   the old eight-site decoder at n = 12 and sigma 6 sorted after prediction,
   and an identity control shifting clean predictions by one level cyclically.
   Test gain invariance exactly and check the effect of changing angular
   resolution separately if warranted. Stresses are examples, not exhaustive.
4. Primary success requires the entire independently computed even-sector
   intervals for both sorted weights at 2+i and 2-i within .03 on a call.
   Additionally score 1+i and all three together. Use the archived cosine
   mean and positive gap boxes, combined outward. Report calls, misses,
   boundary overlaps and abstentions, including every failed level.
   Check the assumed moment reserve against the even boxes. Report the
   missing sign separately. Simulate both branch exchanges and price
   one signed odd quadrature at zero time, using the same unknown positive
   gain and a fixed phase convention. No sign enters the primary score.
5. Commit the protocol and code, seal observations and forecasts in Git
   before grading. Use FormalGen and Lean for the conditional algebra and
   check the empirical record separately. The generator and references
   share spectral seeds and model assumptions. Neither is a measurement
   of a black hole. No critical-axis, global uniqueness or new-level claim.

carrier: catalytic_tape
geometry: symmetry of the odd angular wave and frequency ratios of Gaussian norms
tape-native loop: borrow centered packets, shift gain, extract predictions, undo and verify their digest
repro: bash ../compass_cpu.sh waves251.py --check then bash ../compass_cpu.sh observe251.py --check
hardware dependency: none
