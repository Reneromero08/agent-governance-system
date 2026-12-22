# A sign prediction before the gas challenge

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types

Research-Gate: diagnostic proof before generating the gas records. The source dimension and simple-sector checks have run. No dual reading was used here.

The two candidates differ by the Legendre symbol ψ. A wrong inversion therefore gives g=f⊗ψ. Write this as a Gauss sum of f(z+a/p) with weights ψ(a). For each unit a choose d inverse to a mod p and b=(ad−1)/p. The determinant-one matrix with rows (a,b) and (p,d) belongs to Γ₀(p) and sends z−d/p to a/p−1/(p²z). Its weight factor is (pz)^k. Therefore reversal at p² simply replaces a by −d in that sum. The weight changes by ψ(−1).

Consequently W(p²)g = ψ(−1)g. The first dual coefficient must be −1 at 7 and +1 at 5 on the wrong branch. The p-th must vanish. On the true branch the first is 1/p, the p-th divided by p^(k/2) is the arithmetic return. This is an extra falsifier. Only the 1/p criterion selects the phase.

For correct branches, the absolute dual coefficient at index n prime to p is bounded by n^((k+1)/2). For index pn, divide by p^(k/2) and bound by 4 n^((k+1)/2) using the old and new reversal identities. For the wrong branch the same bounds follow by the sign identity. Midpoint Fourier extraction using 8p phases therefore has a common tail for each target h in {1,p}. The omitted indices are h+8pj, j≥1. Charge 4(1+8p/h)^((k+1)/2) exp(−8πp) divided by 1−2^((k+1)/2) exp(−8πp).

Carrier: software_orbit
Geometry: inversion permutes a Gauss sum
Tape-native loop: test the forced sign of the competing phase
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
Hardware dependency: none
