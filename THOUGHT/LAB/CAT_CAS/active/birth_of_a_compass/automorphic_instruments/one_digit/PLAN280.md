# Study 280. Does the even contrast recover the infinite odd wave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify280.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover the odd line from the even Fourier data and test exact rank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves coefficient ratios at fixed spectral windows
Research-Gate: diagnostic single and theory test on previously used levels, no optimization claim

Prediction before evaluating the new rows. For a unit-normalized reflection-even cusp form F and split prime p, take the coefficient at m of (T_p minus T_conjugate(p)) F. Call the result H(p,m). If the odd eigenspace at this eigenvalue is simple, every nonzero such row is proportional to its entire odd wave. Commutation predicts a symmetric rank-one matrix on prime columns. The strongest simple alternative is the old three signs alone. Test magnitudes and composite columns as well.

* Reuse the 76 seeds, fixed Study 278 grids, uncertainty and radius 25. No new bands. Spend one inversion per seed in three single-thread shards, at most one hour each. Replace the divisor envelope by 150 times length, including in the tail. Derive it for the canonical partner from the Study 270 and 271 odd estimates on IDs 0 through 11. Elsewhere condition on the bound. Do not impose Hecke products inside the inversion.
* Use p = 2+i, 3+2i, 4+i. Include every m = u+iv with u>v>0 and norm(p) norm(m) at most 625. Include both divisor corrections. Normalize at 2+i. Compare every nonreference interval with the archived radius-23 odd fits as point predictions. Record misses, zero-containing intervals and unavailable denominators. Separately compare with the established odd norm-13 intervals on the first twelve. Require a nonzero anchor row and overlap on all twelve for the proposed window link. Check all common row coordinates and three-prime minors.
* Cycle the odd levels by one, and omit divisor corrections while keeping the correct normalization. Count abstentions against the denominator. Test the analytical claim against an extra even component and against failure of odd simplicity. Stop on this panel, including failed controls. No held-out population, new existence claim, tuning or claim of unique even identity.

Carrier: catalytic_tape
Geometry: conjugate Hecke differences and odd Fourier projection
Tape-native loop: borrow the inversion interface, replace the envelope, recover ratios and restore bindings
Repro: bash ../compass_cpu.sh verify280.py --check
Hardware dependency: none
