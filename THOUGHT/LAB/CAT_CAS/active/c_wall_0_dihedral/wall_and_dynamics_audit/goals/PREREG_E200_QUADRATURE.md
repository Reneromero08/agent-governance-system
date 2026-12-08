# PREREG E200 - the algebraic-orbit quadrature sign at the boundary

**Status:** declared before the audit. The audit is software; the QEMU mode 7 gives the host
oracle and random controls.

**Frame:** bridge. It carries the E68b quadrature sign and the orientation test.

**Carrier:** software_orbit
**Geometry:** the E68b map `s_x=a^x mod N`; the I/Q grating; the complex FFT peak; the
quadrature sign; the dihedral tables N=64/128/256/512
**Repro:** python3 experiments/E200_quadrature.py
**Hardware dependency:** none (software + QEMU readout)

**Construction inputs:** the E68b map for a=3; the I/Q FFT; the dihedral tables; the QEMU
mode 7.

**Verification inputs:** the recovered order r; the d/N-d table identity; the quadrature
sign; the candidate vs the orientation; the host oracle; the random; the SHAs.

**Hypothesis:** the quadrature sign is a public bit of the (a,N) map; it is the same for the
d and N-d tables, so the candidate scores 1/2 on the pair.

**Predicted outcome:** the r recovered; the q public; the candidate 0.500; the host oracle
1.000; the random 0.50.

**Falsification:** a quadrature sign that differs for d and N-d; a candidate above 0.50.

## Tests

```text
T1-4  for N=64/128/256/512: the E68b map recovers r.
T5-8  for N=64/128/256/512: the d and N-d tables are bit-identical.
T9    the quadrature sign is a public bit (same for every N).
T10   the quadrature candidate is at paired chance (0.5).
T11   the host-written oracle is 1.00.
T12   the random sign is at chance.
T13   the device is faithful over every secret tape.
T14   every secret tape restores.
T15   no general RSA break; no poly(log N) route.
```
