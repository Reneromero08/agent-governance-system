# E177 - the tape-native dihedral coset probe

**Prereg:** `goals/PREREG_E177_DIHEDRAL_TAPE.md`
**Code:** `experiments/E177_dihedral_tape.py`
**Run:** `experiments/E177_run.txt`
**Data:** `experiments/E177_dihedral_tape.json`

**Frame:** bridge. It carries the single-coset, info-cheap, and random-coset-null
families.

---

## 1. Why this run exists

The strong-sampling line (`7_decoder/49_the_decoder/49_2c_strong_sampling.py`) establishes
that one dihedral coset is `I/2`, the slope is information-cheap, and recovery is a
search. E177 carries the coset samples and the candidate log-likelihood scores on the
catalytic tape, with a random-coset null, so the wall is measured on the tape.

## 2. The measurement

```text
N 64; slope identified up to N-d; 200 trials; tape 96 cells

coset probability       min 0.000  max 1.000  mean 0.507
single-coset coherence  0.0057
T=1   recovery          0.020   null 0.010
T=16  recovery          0.915
T=32  recovery          0.995
null  T=32 recovery     0.010

tape true   est 27  py 27  read True  restore True  cells 96
tape null   est  5  py  5  read True  restore True  cells 96
```

## 3. Checks

```text
PASS  10/10
T1    the coset probability is normalized and mean 1/2.
T2    the single-coset coherence is < 0.1.
T3    the single-coset recovery is at chance (<= 0.2).
T4    the T=16 recovery is >= 0.85.
T5    the T=32 recovery is >= 0.95.
T6    the random-coset null recovery is <= 0.2.
T7    the true-mode tape read matches and restores.
T8    the null-mode tape read matches and restores.
T9    the tape argmax equals the Python argmax.
T10   no jackpot, no general RSA, no poly(log N) claim.
```

## 4. What it means

One coset carries zero information about the slope: the coherence is `0.0057` and the
recovery is `0.020`, at the `2/N` chance level. The slope is information-cheap: 16
cosets recover it at `0.915`, 32 at `0.995`. The random-coset null stays at `0.010`.

The tape carries the samples and the quantized log-likelihood scores, the argmax is the
same as the Python readout, and the tape restores byte-for-byte. The closed loop does
not expose the hidden reflection from one coset. It confirms the wall: the information
is in the collection, and recovery is an `O(N*T)` search, not a closed-loop invariant.

Verdict: `DIHEDRAL_TAPE_WALL_CONFIRMED`.

## 5. The wall

```text
1  one coset is at chance; the coherence is 0.0057.
2  T=16 recovers 0.915 and T=32 recovers 0.995; the information is cheap.
3  the random-coset null is 0.010; the readout is not keyed on a stored statistic.
4  the tape carries the samples and the scores and restores.
5  recovery is an O(N*T) search, not a closed-loop invariant.
6  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: catalytic_tape
geometry: the dihedral coset sample tape and the candidate score tape
tape-native loop: sample -> score -> argmax -> uncompute -> SHA verify
repro: python3 experiments/E178_dihedral_budget.py (planned)
hardware dependency: none
```

The next probe is the compute-hard budget on the tape: a poly(n) candidate budget
against the full N search. The expected result is the wall, measured rather than
asserted.

No jackpot.
