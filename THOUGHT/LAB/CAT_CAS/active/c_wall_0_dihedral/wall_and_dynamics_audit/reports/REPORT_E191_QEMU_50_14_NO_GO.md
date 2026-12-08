# E191 - the 50.14 fixed-point construction and the signed-ramp no-go

**Prereg:** `goals/PREREG_E191_QEMU_50_14_NO_GO.md`
**Code:** `experiments/E191_qemu_50_14_no_go.py`
**Device:** `experiments/E190_qemu_secret_oracle.c` (mode 0 scan, mode 7 secret)
**Run:** `experiments/E191_run.txt`
**Data:** `experiments/E191_qemu_50_14_no_go.json`

**Frame:** bridge. It carries the forward and backward fixed points, the two signed ramps,
the random direction, and the secret oracle.

---

## 1. Why this run exists

E190 showed the secret oracle is the only source of the signed ramp. The 50.14 construction
is the physical fixed-point search. E191 tests whether it can supply the signed ramp
without reading the public table.

## 2. The measurement

```text
N      forward fixed   phase       backward fixed   original   phase        W
64       13             +2 pi 13/64     12            51       -2 pi 13/64   +13/-13
128      29             +2 pi 29/128    28            99       -2 pi 29/128  +29/-29
256      57             +2 pi 57/256    56           199       -2 pi 57/256  +57/-57
512     113             +2 pi 113/512  112           399       -2 pi 113/512 +113/-113
```

A forward scan returns `d` with the `+d` ramp. A backward scan returns the other fixed
point, `N-d`, with the `-d` ramp. The construction can produce either signed ramp by
choosing the direction. Each fixed direction predicts one label and scores 0.50 on the
paired orientation; the random direction scores 0.50; the secret oracle scores 1.00.

## 3. The no-go proof

```text
The 50.14 construction is a scan of the public score table. The table has two symmetric
fixed points, d and N-d. A forward scan returns d; a backward scan returns N-d. The
construction can produce either signed ramp by choosing the direction, but the direction
is a public convention: it is not a function of the hidden label. Under sigma: d <-> N-d
the table is invariant, so the public construction's output distribution is invariant.
Any fixed direction predicts one label and scores 1/2 on the pair; any public
randomization scores 1/2 in expectation. The oracle selects the direction from the hidden
label and scores 1. The missing resource is the orientation bit. Therefore the 50.14
fixed-point construction cannot supply the signed ramp without reading the public table;
it reads the table and returns the unordered pair.
```

The experiment confirms every premise: the forward/backward fixed points, the fixed
phases, the `+d/-d` windings, the 0.50 fixed/random directions, and the 1.00 secret oracle.

## 4. What it means

The 50.14 fixed-point construction is a public search. It supplies the unordered pair
`{d, N-d}`; the orientation is the missing bit. The secret oracle is the only 1.00. The
line is closed at the information boundary. No general RSA break and no `poly(log N)` route.

Verdict: `FIXED_POINT_CONSTRUCTION_PAIR_ONLY_SIGNED_RAMP_NO_GO`.

## 5. Checks

```text
PASS  55/55
```

The checks cover the device identity, the table identity, the forward and backward fixed
points, the fixed phases, the `+d/-d` windings, the fixed and random paired chance, the
secret oracle, the secret `+d/-d` windings, the scan and secret SHA-256 tapes, RESTORE, and
the no-jackpot clause.

## 6. The closure

The 50.14 construction cannot supply the signed ramp. It reads the public table, which is
even, and returns the unordered pair. Any public choice of direction is a convention and
scores 0.50 on the orientation. The only 1.00 is the secret oracle, and the secret is the
hidden order. The line is closed at the information boundary.

## Next step

```text
carrier: qemu_phase
geometry: the 50.14 fixed point returns the pair {d, N-d}; the signed ramp requires the secret
tape-native loop: scan -> pair -> no sign -> read -> uncompute -> SHA verify
repro: python3 experiments/E191_qemu_50_14_no_go.py
hardware dependency: none (QEMU device)
```

The device line is closed. The only remaining route is a physical process that supplies the
secret orientation; the 50.14 construction is not it. No further QEMU experiment can
advance the line. The jackpot is not reached.

No jackpot.
