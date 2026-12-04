# PREREG E111 - the Griffiths-Niu semiclassical QFT

**Status:** declared before the formal E111 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the work register w bits (state 2^(w+1)), the
semiclassical QFT (k=0..t-1, power 2^(t-1-k), correction from the lower measured bits),
the E39 controlled-U, the E23 tape. No r and no c are supplied.
VERIFICATION INPUTS: the sampled distribution vs qpe_distribution, the order, pow, the
factor, the tape digest, the state, and the r>1e5 cases.

**Claim ceiling:** the semiclassical QFT at w=21-22, r>1e5, and the distribution match at
small N. The state 2^(w+1) exceeds the tape; the RAM run records the wall.

## The convention

```text
k=0..t-1; power 2^(t-1-k); theta=-pi sum_{l<k} x_l 2^-(k-l); x |= bit<<k.
Validated against qpe_distribution at N=15,21,33 (TV<0.05 target).
```

## Tests

```text
T1  the sampled distribution matches qpe_distribution.
T2  the source recovers r>1e5 at w=21,22.
T3  pow(a,r,N)=1 and the factor follows.
T4  the tape bits read and restore.
T5  the state 2^(w+1) exceeds the 2^20 tape at w=21,22.
```
