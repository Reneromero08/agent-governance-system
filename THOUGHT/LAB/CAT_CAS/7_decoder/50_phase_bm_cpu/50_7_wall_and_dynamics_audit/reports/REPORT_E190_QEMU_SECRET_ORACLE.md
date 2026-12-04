# E190 - the secret phase oracle and the information-boundary closure

**Prereg:** `goals/PREREG_E190_QEMU_SECRET_ORACLE.md`
**Code:** `experiments/E190_qemu_secret_oracle.py`,
`experiments/E190_qemu_secret_oracle.c`
**Build:** `experiments/E182_build_qemu.sh` with `DEVICE_C=E190_qemu_secret_oracle.c`
**Run:** `experiments/E190_run.txt`
**Data:** `experiments/E190_qemu_secret_oracle.json`

**Frame:** bridge. It carries the secret oracle pair, the public controls, and the
information-boundary closure.

---

## 1. Why this run exists

E189 proved every public preparation is information-absent for the `d` vs `N-d`
orientation. E190 asks whether a phase-sensitive oracle coupling exists that does not read
the public table. Mode 7 prepares the ramp internally from a secret register.

## 2. The measurement

```text
N      secret d W   secret N-d W   oracle   public scan/even/alg/random
64       +13          -13          1.00     0.50
128      +29          -29          1.00     0.50
256      +57          -57          1.00     0.50
512      +113         -113         1.00     0.50
```

The device prepares `phi_k = 2 pi secret k / N` internally, and the signed winding is `+d`
for secret `d` and `-d` for secret `N-d`. The device's phase vector matches the integer
ramp; the score region is zero for the secret cases; the SHA-256 digest covers the zero
scores, the secret, and the phases. The public scan, even, algebraic, and random phases stay
at 0.50.

## 3. What it means

The oracle coupling is live: given the secret, the device prepares the signed ramp and
labels both orientations. It does not read the public table; the only input is the secret
register. The public channels remain at chance.

The secret is the hidden order. E189 proved no public function of the even data can supply
it. The line is therefore closed at the information boundary: the device, the carrier, the
readout, and the representation are not the wall; the secret is. The jackpot requires the
secret, which is the hard problem.

Verdict: `SECRET_ORACLE_COUPLING_LIVE_PUBLIC_CHANNEL_CLOSED`.

## 4. Checks

```text
PASS  52/52
```

The checks cover the table identity, the scan, the secret `+d/-d` windings, the internal
phase ramps, the secret SHA-256 tapes, the zero score region, the oracle accuracy, the
public scan-equals-secret-d identity, the public paired accuracy, the public fidelity, the
public SHA-256 tapes, the layout, RESTORE, and the no-jackpot clause.

## 5. The closure

The device line is closed. The only source of the orientation is the secret register. A
physical process that couples to the hidden label without the host writing it is the only
remaining route; the QEMU stack has no such process. The 50.14 construction would have to
be that process; the record's 50.14 fixed point is public and returns `d` for both
orientations.

## Next step

```text
carrier: qemu_phase
geometry: the secret oracle is the only channel that supplies the signed ramp; it is not public
tape-native loop: secret -> ramp -> winding -> read -> uncompute -> SHA verify
repro: python3 experiments/E190_qemu_secret_oracle.py
hardware dependency: none (QEMU device)
```

No further device mode can advance the line. The next move is either a physical oracle
coupling that does not read the public table, or the closure of the 50.14 line. The jackpot
is not reached.

No jackpot.
