# A gas-only test of the missing prime and the ambiguous phase

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types

Research-Gate: diagnostic transfer theorem on a fixed panel. No optimization. Compare with the learned spatial return and the local Hecke determinant. The purpose is to remove all access to the target's spatial values, prime table and basis. A cost increase is expected. No claim of faster reconstruction.

## Freeze before acquisition

Take every normalized newform of level 7 in weights 12 and 24 and every level-one eigenform of those weights. Delete the multiples of 7, once with the principal and once with the quadratic character. Include every level-one eigenform and level-5 newform of weight 24 with each quartic character mod 5. These are 56 masked records if the dimension checks pass. Level 7 is new to this experiment. No imported catalogue or fitted site. Use exact cusp bases and signed eigenspaces for the independent source. Require simple roots in each sector under T₂, with T₂+T₃ as the sole fallback if repeated. Require the correct dimensions. Stop and record any unresolved spectra.

The sensor receives k and one anonymous complex Dirichlet record at s=k/2+24+2πij/log(896) for −3584<j<3584. Order alone cannot be used. Supply a character modulo one prime at most 21, the level-one or primitive prime-level source promise, normalization a₁=1, the recurrence at good primes, the analytic coefficient bound and inversion law. No target basis, labels, old scores, true mask, coefficients or spatial access. Real and imaginary ticks at 2⁻²¹² with complex error at most 2⁻²¹¹, including the omitted tail. Charge the tail again when inferring the first 448 coefficients. Enclose all errors simultaneously. Use one numerical thread per stage, no parallel matrix pools. No permanent raw trace needed. Bind the bytes by digest and reproduce from source.

Extract coefficients by Fejér-weighted demodulation and an interval Gram solve. Determine the erased prime from the zero of the local determinant. Enumerate all character square roots consistent with the measured determinant on a primitive root. Forecast two indistinguishable choices under the local test. For each candidate remove its phase and compute the first and p-th dual coefficients via 8p midpoint phases at height 1/2. Keep only candidates whose first coefficient can equal 1/p. Test whether this uniquely resolves both local branches. For uniqueness use only that normalization. Then require the returned p-coefficient divided by p^(k/2) to select either the level-one envelope or one signed outside value, with radius below 1/512. Compare every result to withheld arithmetic, include the wrong phase and opposite sign controls, and count any unresolved outcomes. Keep the same budget even on failure.

## Scope

A finite gas integral cannot certify automorphy against free changes at arbitrarily many primes. This test assumes the stated families. For a mixed wave even the unit normalization can fail. A local mask discovery and a dual normalization check are distinct from supplying the functional equation itself. Offline construction, number of calls, precision, runtime and limits must accompany any outcome.

Carrier: software_orbit
Geometry: separated logarithmic frequencies and dual cusp normalization
Tape-native loop: recover a local determinant, challenge its square roots, read one returned trace
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
Hardware dependency: none
