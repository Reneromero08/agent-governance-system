# E180 - the tape-native 50.14 fixed-point map

**Prereg:** `goals/PREREG_E180_FIXED_POINT_MAP.md`
**Code:** `experiments/E180_fixed_point_map.py`
**Run:** `experiments/E180_run.txt`
**Data:** `experiments/E180_fixed_point_map.json`

**Frame:** bridge. It carries the true-map, full-scan, and random-coset-null families.

---

## 1. Why this run exists

E179 closes the N-candidate relaxation. E180 tests the 50.14 scalar map: the fixed point
of a public verifier, with the full scan control and the random-coset null. The question
is whether the wall is the N-candidate representation or the forward time.

## 2. The measurement

```text
N=256    M=384   accept 1.000   found 0.990   med_steps  61   frac 0.238
N=512    M=432   accept 1.000   found 1.000   med_steps 116   frac 0.228
N=1024   M=480   accept 1.000   found 1.000   med_steps 274   frac 0.267

tape true   fixed 43   scan 43   steps 42   read True   restore True   cells 433
tape null   fixed 85   scan 85             read True   restore True   cells 433
            target_hit False
```

## 3. Checks

```text
PASS  11/11
T1    the public verifier accepts the true slope at N=256.
T2    the public verifier accepts the true slope at N=512.
T3    the public verifier accepts the true slope at N=1024.
T4    the forward scan finds the true slope for every N.
T5    the forward steps are O(N) (median fraction in (0.1, 0.9)).
T6    the forward steps grow with N.
T7    the tape map reaches the same fixed point as the scan at N=512.
T8    the tape restores.
T9    the map state is O(1): one x cell plus the public samples.
T10   the random-coset null target hit is at chance (<= 0.2).
T11   no jackpot, no general RSA, no poly(log N) claim.
```

## 4. What it means

The 50.14 map is public and scalar: `f(x) = x` if the verifier accepts, else `x+1 mod
N`. The fixed point is the true slope. The forward scan finds it in `0.238 / 0.228 /
0.267` of N steps, and the steps grow with N. The tape carries the map in one state cell
plus the public samples, reaches the same fixed point, and restores. The random-coset
null finds its own slope, never the target.

This is not the N-candidate representation wall. The map is O(1) space. The wall is the
forward time/substrate: the tape is a forward substrate, so finding the fixed point is
the O(N) scan. The 50.14 poly claim is conditional on a reversible/CTC fixed-point
substrate, which the tape is not.

Verdict: `FIXED_POINT_FORWARD_SUBSTRATE_WALL`.

## 5. The wall

```text
1  the map is public; the fixed point is the true slope.
2  the forward scan is O(N) steps and grows with N.
3  the tape carries the map in O(1) state and restores.
4  the random-coset null is at chance.
5  the wall is forward time/substrate, not N-candidate representation.
6  the tape-native 50.14 route is closed; the crossing needs a reversible/CTC substrate.
7  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: coupled_oscillator (specified, not built) or a different problem class
geometry: a continuous-phase substrate whose fixed point is reached by relaxation
tape-native loop: not applicable; the tape is forward and needs the O(N) scan
repro: goals/HARDWARE_CELL_SPEC.md (specified) or a new problem-class harness
hardware dependency: required for the substrate test
**Direction lock:** the primary hardware is the QEMU stack (`DIRECTION_LOCK.md`);
the coupled oscillator is an optional probe. The next hardware is `qemu_phase_tape`.
**Tape-native status:** exhausted
**Representation proof:** the 50.14 map is O(1) space but O(N) time on a forward tape;
the tape returns the fixed point only by the scan.
```

The tape-native RSA, dihedral, and fixed-point lines are closed. The next test is a
different substrate or a different problem class, not another tape readout.

No jackpot.
