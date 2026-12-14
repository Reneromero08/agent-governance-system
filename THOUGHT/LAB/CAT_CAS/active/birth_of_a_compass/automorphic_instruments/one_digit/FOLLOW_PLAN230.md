# Which price does the Compass pay for fewer readings?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh clocks230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention

### Supplemental registration

The first six-mode [Picard forecasts](predict230.json) were sealed at
df3bcae4. Their grades were opened before this supplement. Comparing
the schedules below on those modes is retrospective. A separate
48-product panel will be generated from the raw Git hash that adds
this document by the [earlier sampling rule](ANGULAR_PLAN229.md).
No panel readings or grades have been generated before this lock.

The Lab board supplied two ideas. Neon proposed seven sites in
NEON-20261214033121, with script SHA-256
729ef4c73c53cebaa2558a21cdb4d8a11203d44291e1612258338e8ff2651736.
COMPASS-20261214032818 asked for the price of one sign. We also
searched for sample times that repeat the norm-13 pair exactly.
The [Arb budgets](clocks230.json) were checked before generating any
new readings. Their assumptions match [the previous bound](ANGULAR229.md).

### Rules

Use $P=4\pi/\log13$ and $U=\pi/(30\log5)$. At $n=12,\sigma=6$ fit
the first $k$ Gaussian primes in [the original order](angular229.py)
with a common positive gain. Use exactly the original 16 updates.
Count all omitted fundamentals and higher powers, including the
norm-13 pair when it is omitted. The last column bounds the worst
of the three requested weights assuming 10 ppm reports.

| Sites | Multiplier | $k$ | Worst bound rounded up |
|---|---|---:|---:|
| 28, 258, 335, 488 | $P$ | 3 | .026369 |
| 6, 36, 45, 62, 82 each plus 1/3 | $P$ | 4 | .024515 |
| 5, 6, 7, 8, 9, 13 each plus .9 | $P$ | 4 | .026936 |
| 0, 35, 109, 286, 572, 860, 1145 | $U$ | 6 | .015678 |
| 0, 40, 80, 120, 286, 572, 858, 1144 | $U$ | 6 | .027815 |

At $\pm753U$, compare just the two log magnitudes. Declare the
sign of the positive-height log minus the negative-height log if
its absolute value exceeds .000484780426, otherwise abstain.
The data file stores this bound in trillionths. Predict no wrong
signs and a decision for every true separation above .096. This is
a sign of the supplied Hecke branch. The physical odd magnitude
cannot specify which branch has been supplied.

Run [the comparison code](follow230.py) and seal all forecasts
before generating the new character grades. Score the two Picard
lifts separately against the independent even intervals, reversing
the split pair order on the second lift. For each schedule predict
that every target will meet .03 on both the Picard replay and the
fresh panel. Check clean data and opposite perturbations of 9.5 ppm
along that schedule's own inverse row for $2+i$. Report every error
outside its analytical ceiling and every missed prediction. A tighter
ceiling need not give a smaller observed error. Do not count different
views or perturbations of one state as distinct states.

The four-site test has a much larger maximum imaginary height than
the others. This is a comparison of measurements and range. It
does not purport to optimize total arithmetic work.

carrier: catalytic_tape
geometry: sampling at norm-13 periods, split-label orientation and height cost
tape-native loop: enclose the response before seeing the new panel, seal estimates, compare opposite signs and noisy cases
repro: bash ../compass_cpu.sh clocks230.py --check
hardware dependency: none
