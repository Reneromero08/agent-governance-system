# Forecast for the returned wave

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar

Pinned learner output SHA-256 `e1948b844d6bb72cf1c7c68809cafa0d1129c9932b4ff223ffb88eb1c8730029`.
No challenge wave contributed to this file. Five periods (3,5,8,5,4), minimum translation counts (2,4,2,3,1). Quarter shift alone only for the last. Each site uses (1+p²) times that number of twisted point readings before reuse.

Set m=k/2. The untwisted survivor H deletes multiples of p. Reverse at p² by D(z)=(pz)^(-k)H(−1/(p²z)). Fold by U_p and delete multiples by P. The sensor reads p^(−m) P U_p D / H.

* For level one, H=f−a_p f(pz)+p^(k−1) f(p²z). Thus D=f/p−a_p f(pz)+p^k f(p²z). Predict −(1−1/p)a_p/p^m. The rule allows 1/64 normalized error and calls magnitudes above 0.723, 0.786, 0.732 incompatible for p=2,3,5 respectively.
* For level p new with Fricke sign w, a_p=−w p^(m−1). Now H=f−a_p f(pz). Thus D=f/p+w p^m f(pz). Predict w(1−1/p²). All must be incompatible, with the sign positively recovered at both sites. Reversing the sign must fail.

Predict 5 distinct reference sources, 25 masked member cases, 29 distinct new sources (3+8+18), 50 masked challenges and 150 tested ratios. No tuning, no substitutions. See PLAN.md.

Carrier: software_orbit
Geometry: compressed inversion
Tape-native loop: translate, invert, fold and compare
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error test.py --check
Hardware dependency: none
