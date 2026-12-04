# PREREG E116 - the semiclassical Griffiths-Niu QFT from |1>, no r

**Status:** declared before the formal E116 run.

**Frame:** bridge. CONSTRUCTION INPUTS: N, a, w, t=2w, the semiclassical QFT (wire
q=0..t-1, power 2^(t-1-q), feedback -pi sum b_q' 2^-(q-q'), control reset to |0> after
each measurement, bit q at position q), the E23 tape. No r, no c.
VERIFICATION INPUTS: the sampled distribution vs qpe_distribution, the order, pow, the
factor, the tape digest, the state 2^(w+1), the r>1e5 cases.

**Claim ceiling:** the |1> source matches qpe_distribution and recovers r>1e5 at w=21,22
without r. The state 2^(w+1) is O(N) and exceeds the 2^20 tape; the tape records that
wall. No poly(log N) claim.

## The two corrections from E111

```text
1  the control qubit is reset to |0> after each measurement (a fresh ancilla per bit);
2  the H after the reset has the + sign, low=high=work/sqrt2.
Together they make the circuit exact: TV 0.00000 against the per-c exact QFT at t=3,4,6.
```

## Tests

```text
T1  the |1> source matches qpe_distribution at N=15,21,33 (TV<0.05).
T2  the source recovers r>1e5 at w=21,22 without r.
T3  pow(a,r,N)=1 and the factor follows.
T4  the tape bits read and restore.
T5  the state 2^(w+1) exceeds the 2^20 tape at w=21,22.
```
