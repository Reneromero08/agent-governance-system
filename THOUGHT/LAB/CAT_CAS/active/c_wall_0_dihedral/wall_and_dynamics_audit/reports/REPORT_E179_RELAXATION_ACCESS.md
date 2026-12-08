# E179 - the tape-native relaxation access model

**Prereg:** `goals/PREREG_E179_RELAXATION_ACCESS.md`
**Code:** `experiments/E179_relaxation_access.py`
**Run:** `experiments/E179_run.txt`
**Data:** `experiments/E179_relaxation_access.json`

**Frame:** bridge. It carries the relaxation, full-search, and random-coset-null
families.

---

## 1. Why this run exists

E177/E178 map the dihedral wall from both sides: information-cheap, compute-hard. E179
tests a different access model, a relaxation over the candidate space, and records the
representation bound if it does not scale.

## 2. The measurement

```text
N=64    full 1.000   relax 1.000   null 0.020
N=128   full 1.000   relax 1.000   null 0.020
N=256   full 1.000   relax 1.000   null 0.010

tape relax true   est 38   py 218   read True   restore True   cells 1024
tape relax null   est 25   py 231   read True   restore True   cells 1024

state for n=21    8,388,608 cells   vs cap 1,048,576   exceeds True
```

The tape estimate and the Python estimate are the pair `{d, N-d}`: `38 + 218 = 256` and
`25 + 231 = 256`. The dihedral slope is identified up to the fold; the hit metric
accepts both.

## 3. Checks

```text
PASS  11/11
T1    the N=64 relaxation matches the full search >= 0.9.
T2    the N=128 relaxation matches the full search >= 0.9.
T3    the N=256 relaxation matches the full search >= 0.9.
T4    the random-coset null hit is at chance (<= 0.2).
T5    the full-search control is >= 0.9.
T6    the relaxation tape read matches and restores.
T7    the null tape read matches and restores.
T8    the tape true argmax is the same dihedral slope as Python.
T9    the relaxation state is linear in N (cells/N < 5).
T10   for n=21 the relaxation state exceeds the 2^20 tape cap.
T11   no jackpot, no general RSA, no poly(log N) claim.
```

## 4. What it means

The relaxation readout works at small N: it matches the full search at `1.000` and the
random-coset null is at chance. The tape carries the score and probability state and
restores.

But the relaxation does not compress the candidate space. Its state is `N` scores plus
`N` probabilities, so it is `2N` cells, linear in N. For the dihedral HSP `N = 2^n`,
`n=21` needs `2^23` cells against the `2^20` cap. The relaxation is a different `O(N)`
readout, not a poly(log N) access model. The wall is the candidate dimension, not the
search algorithm.

This is the representation proof for the tape route: any readout that carries a
distribution over the N candidates needs at least N cells; the tape cannot hold the
candidate space for a cryptographic N. The relaxation does not cross the lattice wall.

Verdict: `RELAXATION_O_N_NO_CROSSING`.

## 5. The wall

```text
1  the relaxation matches the full search at N=64/128/256.
2  the random-coset null is at chance.
3  the tape carries the relaxation and restores.
4  the relaxation state is 2N cells, linear in N.
5  for n=21 the state is 2^23 cells against the 2^20 cap.
6  the wall is the candidate dimension; the relaxation is O(N), not poly(log N).
7  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: catalytic_tape
geometry: the 50.14 public fixed-point map, with no candidate enumeration
tape-native loop: borrow -> disturb -> fixed-point iteration -> invariant -> uncompute -> SHA verify
repro: python3 experiments/E180_fixed_point_map.py (planned)
hardware dependency: none
```

The next access model has to avoid an N-candidate distribution entirely. The 50.14
fixed-point map is the candidate: it is built from public data and does not enumerate
the secret space. If it also needs N cells, that is the same representation proof and
the tape route is closed at the lattice wall.

No jackpot.
