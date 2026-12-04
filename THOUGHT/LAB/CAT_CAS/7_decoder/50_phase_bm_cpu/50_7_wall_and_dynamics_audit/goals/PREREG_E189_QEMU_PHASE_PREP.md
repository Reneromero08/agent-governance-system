# PREREG E189 - the public algebraic-preparation information-absence test

**Status:** the E68b control, the public preparation set, and the invariance proof were
fixed before the passing run. A first smoke test called the scan with threshold 0 and
could pick an earlier cell than d; the scan now uses the table threshold. The passing run
is `experiments/E189_run.txt`.

**Frame:** bridge. It carries the E68b algebraic map, the public preparations, the random
null, and the oracle selection.

**Carrier:** qemu_phase
**Geometry:** N phase/pi cells; mode 6 signed winding; the E68b map `s_x = a^x mod N` with
the I/Q grating and the FFT peak at `M/r`
**Repro:** python3 experiments/E189_qemu_phase_prep.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the qemu_phase_tape mode 6 readout; the E68b algebraic map at
N=15/21/35/77; the dihedral tables for N=64/128/256/512; the public algebraic map, the
algebraic ramp `2 pi a k / N`, the order ramp `2 pi k / r`, the scan ramp at d, the even
phase, the sign phase, and a random phase; the oracle `+d/-d` ramps.

**Verification inputs:** the E68b order recovery; the table identity and the symmetric peak
pair; the bit-identity of every public phase for d and N-d; the signed winding; the paired
label accuracy; the SHA-256 phase tape; RESTORE; the invariance proof.

**Hypothesis:** the E68b map recovers the order of the public base, but every public
preparation is a function of the even public data, so it is identical for d and N-d and
scores 0.5 on the paired orientation; the oracle selection scores 1.0.

**Predicted outcome:** E68b r recovered; public 0.5; oracle 1.0; SHA-256 unchanged;
RESTORE clears.

## The object

```text
map        s_x = a^x mod N; I_x = cos(2 pi s_x/N); Q_x = sin(2 pi s_x/N)
           FFT peak j = M/r; CF + pow(a,d,N)==1 recovers r; length M=r
device     mode 6 signed winding, REG_WINDING 0x064
public     alg_map, alg_ramp, order_ramp, scan_ramp, even, sign, random
oracle     +d-ramp for d, -d-ramp for N-d
label      pred = d if W >= 0 else N-d; the public phase is the same for both
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each E68b N: the map recovers r.
T3   for each E68b N: the device returns the map winding.
T4   for each E68b N: the SHA-256 map tape is unchanged.
T5   for each dihedral N: the d and N-d tables are bit-identical.
T6   for each dihedral N: every public phase is identical for d and N-d.
T7   for each dihedral N: the full scan hits the public peak.
T8   for each dihedral N: the table has the symmetric peak pair.
T9   for each dihedral N: the device returns every signed winding.
T10  for each dihedral N: the oracle selection labels both orientations.
T11  for each dihedral N and public preparation: the paired accuracy is 0.5.
T12  for each dihedral N: the scan ramp equals the oracle-d ramp and the oracle ramps differ.
T13  for each dihedral N: the SHA-256 phase tape is unchanged.
T14  the score, phase, and factor regions do not overlap.
T15  RESTORE clears the score, phase, and digest tape.
T16  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
