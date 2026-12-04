# PREREG E180 - the tape-native 50.14 fixed-point map

**Status:** declared before the first E180 run. E179 closes the N-candidate relaxation.
E180 tests the 50.14 scalar map: the fixed point of a public verifier, with the full
scan control and the random-coset null.

**Frame:** bridge. It carries the true-map, full-scan, and random-coset-null families.

**Carrier:** catalytic_tape
**Geometry:** the public samples and a single state cell x; the map f(x)=x if verify(x)
else x+1 mod N
**Repro:** python3 experiments/E180_fixed_point_map.py
**Hardware dependency:** none

**Construction inputs:** the dihedral coset samples (k,b) for N=256/512/1024, the public
verifier score(x)=sum b cos(2 pi k x/N) > M/4, the map f, the forward scan, and a
random-coset null.

**Verification inputs:** the verifier acceptance, the fixed point against the scan, the
step count, the tape read/restore, the state size, and the null.

**Hypothesis:** the fixed point is the true slope; the forward scan takes O(N) steps; the
tape carries the map in O(1) state and restores; the random-coset null is at chance. The
wall is the forward time/substrate, not the N-candidate representation.

**Predicted outcome:** the verifier accepts the true slope; the scan finds it in
0.1-0.9 of N steps; the steps grow with N; the tape reaches the same fixed point and
restores; the map state is one cell; the null is at chance.

## The object

```text
N              256, 512, 1024
M              max(4*ceil(sqrt(N)), 48*log2 N)
verify(x)      sum_i b_i cos(2 pi k_i x/N) > M/4   (public, O(M))
f(x)           x if verify(x) else (x+1) mod N
fixed point    min(d, N-d); the scan is the forward O(N) search
tape           M sample cells + 1 state cell; the state is O(1)
null           samples from a random slope; the target hit is chance
```

## Tests

```text
T1  the public verifier accepts the true slope at N=256.
T2  the public verifier accepts the true slope at N=512.
T3  the public verifier accepts the true slope at N=1024.
T4  the forward scan finds the true slope for every N (>= 0.9).
T5  the forward steps are O(N) (median fraction in (0.1, 0.9)).
T6  the forward steps grow with N.
T7  the tape map reaches the same fixed point as the scan at N=512.
T8  the tape restores.
T9  the map state is O(1): one x cell plus the public samples.
T10 the random-coset null target hit is at chance (<= 0.2).
T11 no jackpot, no general RSA, no poly(log N) claim.
```
