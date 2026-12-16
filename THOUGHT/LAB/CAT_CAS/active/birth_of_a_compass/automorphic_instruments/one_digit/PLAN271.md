# Study 271. Which signs survive transfer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families

Enter **entropy is the boundary**. This is a calibration of a readout resolving two signs. Preserve the whole family of permitted answers behind each reply, including when it crosses a decision line.

## Frozen comparison

Keep [270](STUDY270.md) unchanged. The four calibration windows are IDs 0 through 3. Use **every other archived seed**, 4 through 75, in existing order. No new band. These waves were studied in other tests, including contrast work in 269. They were excluded from the four-window calibration. There is no new population claim.

* Keep order 64, real part 7, imaginary times 0 and 98.31. Predict negative $W_{31}$ iff $D>0$ and positive $W_{32}$ iff $|D|>0.13073$. The common gain cancels. Use 0.012 independent absolute error per natural log. Report nominal counts, robust hits, forced errors and unresolved cases separately. Keep every row, including small targets. A counterexample from an occupied interval suffices to disprove universality.
* Score the existing radius-68 Study 260 fits for the finite archive. Use spatial coefficients for an independent numerical cross-check. For the **first eight** transfer windows 4 through 11 also attempt full existence and infinite-tail bounds using the Study 270 method on windows of radius $10^{-7}$. Keep inconclusive bounds open. Distinguish proof on these windows from numerical evaluation on the rest.
* Count which sign questions are constant on each reply. Look for actual collisions in which even changing the meaning of a code cannot work. Check individual sign failures separately from pair failures.

## Independent inference before scoring

The first three norms are 5, 10 and 13. Order 64 multiplies the second target by about 0.068 before radial damping. Order **8** retains the norm-10 factor of −1 while amplifying the norm-13 term. Test a new three-reading instrument at real part 7. Hold the reference at time zero. Compare against $4\pi/\log(13/5)$ for the sign of $W_{31}$, and $4\pi/\log2$ for the sign of $W_{32}$. These times return the other term to its initial phase. Predict $-{\rm sign}(D_{10})$ and $+{\rm sign}(D_{13})$. Use both the zero-error and 0.012 tests. Run the same times at order 64 as a control. Repeat the original times at order 8 as a second control. Count additional readings and report any change in numerical truncation.

Test whether the selected contrasts have a general high-real-part limit. Price any precision tradeoff. Other refinements after seeing scores will be marked exploratory.

Carrier: catalytic_tape
Geometry: signed coefficient projections of complex angular channels
Tape-native loop: subtract the two log readings in borrowed words, extract, reverse and check exact restoration
Repro: bash ../compass_cpu.sh verify271.py --check
Hardware dependency: none
