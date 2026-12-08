# PREREG E199 - the higher-order lift at the public/hidden boundary

**Status:** declared before the audit. The audit is software; the QEMU mode 7 gives the host
oracle and random controls.

**Frame:** bridge. It carries the lift feature family and the orientation identity.

**Carrier:** software_orbit
**Geometry:** the public dihedral table `s(x)=s(N-x)`; the lift features: raw, square,
adjacent product, Fourier magnitude, and the `log N`-selected bispectrum; the orientation
swap `d <-> N-d`
**Repro:** python3 experiments/E199_lift.py
**Hardware dependency:** none (software + QEMU readout)

**Construction inputs:** the public tables for N=64/128/256/512; the lift features; the QEMU
mode 7.

**Verification inputs:** the feature identity for `d` and `N-d`; the lift classifier; the
host oracle; the random; the even-algebra proof.

**Hypothesis:** every lift feature is a function of the even table, so it is invariant under
`d <-> N-d`; the lift classifier is at chance; the host oracle is the only 1.00.

**Predicted outcome:** the features identical; the lift 0.50; the host oracle 1.00; the
random 0.50.

**Falsification:** a lift feature that differs for `d` and `N-d`; a lift classifier above
0.50.

## Tests

```text
T1-4  for N=64/128/256/512: the table and every lift feature are identical for d and N-d.
T5    the lift classifier is at paired chance (0.5).
T6    the host-written oracle is 1.00.
T7    the random sign is at chance.
T8    the device is faithful over every secret tape.
T9    every secret tape restores.
T10   no general RSA break; no poly(log N) route.
```
