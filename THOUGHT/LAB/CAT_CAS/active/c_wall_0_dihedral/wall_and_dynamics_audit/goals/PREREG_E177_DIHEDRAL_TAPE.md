# PREREG E177 - the tape-native dihedral coset probe

**Status:** declared before the first E177 run. The existing strong-sampling result
(49_2c) establishes the information facts; E177 carries the coset samples and the
search scores on the catalytic tape and adds the random-coset null.

**Frame:** bridge. It carries the single-coset, info-cheap, and random-coset-null
families.

**Carrier:** catalytic_tape
**Geometry:** the dihedral coset samples and the candidate log-likelihood scores written
to a dirty tape
**Repro:** python3 experiments/E177_dihedral_tape.py
**Hardware dependency:** none

**Construction inputs:** the dihedral group D_64, a hidden slope d (identified up to
N-d), T coset samples (k,b) with P(b=+1)=(1+cos(2 pi k d/N))/2, and a random-coset null.

**Verification inputs:** the single-coset coherence, the recovery rate at T=1, 16, 32,
the random-coset null, the tape read/restore, and the tape argmax.

**Hypothesis:** one coset is at chance; T=O(sqrt N) cosets recover the slope; the
random-coset null stays at chance; the tape carries the samples and the scores and
restores. The wall is compute, not information.

**Predicted outcome:** T=1 recovery <= 0.2; T=16 >= 0.85; T=32 >= 0.95; null <= 0.2;
the tape restores in the true and null modes.

## The object

```text
N              64; the slope is a pair {d, N-d}
single coset   T=1; zero information on the slope
info-cheap     T=16; recovery >= 0.85
full           T=32; recovery >= 0.95
null           T=32 samples from a random slope; recovery of the target at chance
tape           T sample cells + N score cells; the scores are quantized log-likelihoods
readout        signed argmax of the score tape; uncompute; SHA-256 restore
```

## Tests

```text
T1  the coset probability is normalized and mean 1/2.
T2  the single-coset coherence averaged over random k is < 0.1.
T3  the single-coset recovery is at chance (<= 0.2).
T4  the T=16 recovery is >= 0.85.
T5  the T=32 recovery is >= 0.95.
T6  the random-coset null recovery is <= 0.2.
T7  the true-mode tape read matches and restores.
T8  the null-mode tape read matches and restores.
T9  the tape argmax equals the Python argmax.
T10 no jackpot, no general RSA, no poly(log N) claim.
```
