# PREREG E219 - the Griffiths-Niu semi-classical QPE

**Status:** declared before the E219 run. The algorithm is from the Gemini 4 Neon session.

**Frame:** bridge

**Carrier:** software_orbit
**Geometry:** the work register `v` in `C^N`; `t=2n` sequential control measurements; the
controlled `U^(2^j)` permutation; the feed-forward phase; the post-measurement update; the
continued fraction
**Repro:** python3 experiments/E219_griffiths_niu.py
**Hardware dependency:** none (host CPU; O(2^n) work register)

**Construction inputs:** the public modulus `N`, the public base `a=2`, `t=2n`, the shot
count `S`, and the iterative control bits. No order and no factor enter the construction.

**Verification inputs:** the true order `r`, the measured `k`, the continued-fraction order,
the per-shot success, the uniform-k null, the theoretical `(4/pi^2) phi(r)/r`, the O(2^n)
space, and the no-jackpot clause.

**Hypothesis:** the 42q case `N=10403` (`r=5100`), the 60q case `N=1022117`, and the 72q case
`N=16777207` recover their orders with success at least 0.9; the uniform-k null is at most
0.05; the 60q work register is under 64 MiB and the 72q under 1 GiB; the space is O(2^n)
instead of the standard QPE's 2^(2n).

**Predicted outcome:** the sequential measurement readout matches the standard QPE at 42q and
climbs to 72q with 268 MiB; the null is near zero; the time is O(n 2^n).

**Falsification:** a success below 0.9; a null above 0.05; a space above the bounds; a
continued-fraction failure on the measured k.

## Tests

```text
T1  the 42q case succeeds at least 0.9.
T2  the 60q case succeeds at least 0.9.
T3  the 72q case succeeds at least 0.9.
T4  each success is at least the single-shot P1.
T5  the uniform-k null is at most 0.05.
T6  the 60q space is under 64 MiB and the 72q under 1 GiB.
T7  no general RSA break; O(n 2^n) is still exponential, not poly(log N).
```
