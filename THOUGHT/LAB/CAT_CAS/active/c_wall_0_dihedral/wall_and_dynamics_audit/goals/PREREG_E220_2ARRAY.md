# PREREG E220 - the 2-array Griffiths-Niu QPE at 84/90 qubits

**Status:** declared before the E220 run.

**Frame:** bridge

**Carrier:** software_orbit
**Geometry:** two complex64 arrays `v` and `w`, one scalar `scale`; the permutation through
`a_j^-1`; one inner product for the measurement and the update; `Q=2^28` at N=201306109 and
`Q=2^30` at N=1073217479
**Repro:** python3 experiments/E220_qpe_2array.py
**Hardware dependency:** none (host CPU; 2*N complex64)

**Construction inputs:** the public modulus `N`, the public base `a=2`, `t=2n`, the shot
count `S`, and the iterative control bits. No order and no factor enter the construction.

**Verification inputs:** the true order `r`, the measured `k`, the continued-fraction order,
the gcd factor from `r`, the uniform-k null, the theoretical `(4/pi^2) phi(r)/r`, the 2*N
space, and the no-jackpot clause.

**Hypothesis:** the 15q/42q/84q/90q cases recover their orders; the 84q and 90q are real
separated semiprimes `12289*16381` and `32749*32771`; the gcd from `r` factors both; the
84q space is 3.0 GiB and the 90q 16 GiB; the null is at most 0.05.

**Predicted outcome:** the 2-array backaction matches the 3-array result at 15/42; the 84q
and 90q recover and factor; the 2-array removes the third buffer.

**Falsification:** a success below 0.9 at 15/42/84 or 0.8 at 90; a factor failure; a null
above 0.05; a space above the model.

## Tests

```text
T1  the 15q QPE recovers r and factors N.
T2  the 42q QPE recovers r and factors N.
T3  the 84q QPE recovers r and factors the real semiprime.
T4  the 90q QPE recovers r and factors the real semiprime.
T5  every success is at least P1.
T6  the uniform-k null is at most 0.05.
T7  the 84q is 3.0 GiB and the 90q is 16 GiB.
T8  no general RSA break; the 2-array is still O(2^n).
```
