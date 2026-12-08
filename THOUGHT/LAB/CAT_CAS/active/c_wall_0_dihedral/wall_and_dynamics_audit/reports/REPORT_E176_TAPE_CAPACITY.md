# E176 - the tape capacity and the direct period readout

**Prereg:** `goals/PREREG_E176_TAPE_CAPACITY.md`
**Code:** `experiments/E176_tape_capacity.py`
**Run:** `experiments/E176_run.txt`
**Data:** `experiments/E176_tape_capacity.json`

**Frame:** bridge. It carries the small-order family, the random-base capacity bound,
and the random-phase null.

---

## 1. Why this run exists

E156-E158 close the phase-source route: the small-order orbit is compressed and the
random base needs `lambda ~ 2^2038` control/sample. E176 measures the substrate side
directly. The tape writes the orbit and reads the period by first repeat, with two
cycles so the readout has a repeat to find.

## 2. The measurement

```text
N                 2048 bits; the E156 small-order rows
tape cap          2^20 cells
repeats           2 cycles
readout           first-repeat period on the tape values

r=64     4096 cells    fit True   read True   restore True   period 64
r=256    16384 cells   fit True   read True   restore True   period 256
r=1024   65536 cells   fit True   read True   restore True   period 1024

random base   lambda_bits 2038   cells_bits 2044   fit False   gap 2024 bits
null          65536 cells        restore True    period None
```

## 3. Checks

```text
PASS  18/18
T1    the E156 modulus is 2048 bits.
T2    each small-order orbit has r distinct values.
T3    the tape fits each two-cycle orbit.
T4    the tape read matches the orbit and restores.
T5    the direct period readout returns r for each.
T6    the random-base orbit exceeds the tape.
T7    the capacity gap is at least 2000 bits.
T8    the random-phase null has no period.
T9    the null tape restores.
T10   no jackpot, no general RSA, no poly(log N) claim.
```

## 4. What it means

The tape-native direct readout works for the small-order orbit: the tape holds two
cycles, reads them back, returns the period, and restores byte-for-byte.

The random base is not readout-blocked. It is capacity-blocked. The orbit needs
`2^2044` cells against the `2^20` cap, a gap of 2024 bits. No larger readout or better
basis on the same tape can recover the period, because the tape never holds the orbit.

This closes the tape-native random-base route on this substrate. It does not close the
lattice/dihedral wall, which is a different access problem.

Verdict: `TAPE_CAPACITY_WALL`.

## 5. The wall

```text
1  the small-order two-cycle orbit fits and reads r=64/256/1024.
2  the tape restores in every case.
3  the random-base orbit is 2^2044 cells against 2^20; the gap is 2024 bits.
4  the null has no period.
5  the random base is capacity-blocked, not readout-blocked.
6  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: catalytic_tape
geometry: a small dihedral-coset state on the tape
tape-native loop: borrow -> disturb -> extract the coset invariant -> uncompute -> SHA verify
repro: python3 experiments/E177_dihedral_tape.py (planned)
hardware dependency: none
```

The next probe is the lattice/dihedral wall, not a larger tape.

No jackpot.
