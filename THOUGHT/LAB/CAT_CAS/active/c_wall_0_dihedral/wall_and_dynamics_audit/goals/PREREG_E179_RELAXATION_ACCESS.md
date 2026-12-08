# PREREG E179 - the tape-native relaxation access model

**Status:** declared before the first E179 run. E177/E178 map the dihedral wall:
information-cheap, compute-hard. E179 tests a relaxation readout over the candidate
space, with the full-search control and the random-coset null, and records the
representation bound if it does not scale.

**Frame:** bridge. It carries the relaxation, full-search, and random-coset-null
families.

**Carrier:** catalytic_tape
**Geometry:** the candidate score tape and the probability tape; the relaxation state
is the N-candidate distribution
**Repro:** python3 experiments/E179_relaxation_access.py
**Hardware dependency:** none

**Construction inputs:** the dihedral coset samples for N=64/128/256, the candidate
log-likelihood scores, a replicator/softmax relaxation, the full-search control, and a
random-coset null.

**Verification inputs:** the relaxation argmax against the full search, the null, the
tape read/restore, the tape argmax, the state size, and the representation bound.

**Hypothesis:** the relaxation converges to the full-search argmax at small N; the null
is at chance; the tape carries the relaxation and restores. The relaxation state is
N-dimensional, so for the dihedral HSP N=2^n the tape cannot hold it for n>20.

**Predicted outcome:** relaxation matches full >= 0.9 at N=64/128/256; null <= 0.2; the
tape restores; the state grows linearly; the representation bound closes the tape route.

## The object

```text
N              64, 128, 256
T              2N samples
scores         s(d') for every candidate
relaxation     p <- p * exp(eta*(s-max(s))); normalize; 30 steps
readout        argmax p; full-search control argmax s
null           samples from a random slope
tape           T sample cells + N score cells + N probability cells
proof          N=2^n candidates; cells >= N; N > 2^20 for n > 20
```

## Tests

```text
T1  the N=64 relaxation matches the full search >= 0.9.
T2  the N=128 relaxation matches the full search >= 0.9.
T3  the N=256 relaxation matches the full search >= 0.9.
T4  the random-coset null hit is at chance (<= 0.2).
T5  the full-search control is >= 0.9.
T6  the relaxation tape read matches and restores.
T7  the null tape read matches and restores.
T8  the tape argmax equals the Python relaxation argmax.
T9  the relaxation state is linear in N (cells/N < 5).
T10 for n=21 the relaxation state exceeds the 2^20 tape cap.
T11 no jackpot, no general RSA, no poly(log N) claim.
```
