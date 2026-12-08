# E118 - the exact r-point observable and the CRT failure

**Prereg:** `goals/PREREG_E118_R_OBSERVABLE.md`
**Code:** `experiments/E118_crt_observable.py`
**Run:** `experiments/E118_run.txt`
**Data:** `experiments/E118_r_observable.json`

**Frame:** readout, OFF-FRAME. Measures the observable cost.

---

## 1. The run

```text
N=21      r=6       sum_p=5     maxpow=3     full_err 2.2e-15  crt_nan 9
N=33      r=10      sum_p=7     maxpow=5     full_err 1.7e-15  crt_nan 9
N=100003  r=100002  sum_p=2393  maxpow=2381  full_err 5.3e-15  crt_nan 65
N=99961   r=4165    sum_p=71    maxpow=49    full_err 2.0e-15  crt_err 1.89
N=99989   r=99988   sum_p=3582  maxpow=3571  full_err 6.4e-15  crt_nan 65
N=1943233 r=970154  sum_p=1464  maxpow=953   full_err 5.3e-14  crt_nan 162  hit 4/4  factor [1019,1907]
N=3573103 r=356932  sum_p=231   maxpow=181   full_err 2.4e-14  crt_nan 169  hit 4/4  factor [1811,1973]
```

Checks 5/5:

```text
PASS C1 the exact r-point DP p0 matches the dense p0 (max err < 1e-9)
PASS C2 the CRT per-component product fails somewhere (nan or err > 1e-6)
PASS C3 the dense run recovers r>1e5 at w=21,22
PASS C4 the exact cost is r, not sum_p (r/sum_p > 10 at r>1e5)
PASS C5 the exact DP cost t*r is below 5e7 in-run, and grows with r
```

## 2. The CRT failure

The hope was that the DP over `Z/r` factors over the prime powers of `r`, giving cost
`sum_i P_i^e_i` (poly(log r) for smooth r). It does not. The update operator

```text
T = I + (a/2) S + (conj(a)/2) S^-1,   S = shift by 2^(t-1-j),
```

is not the tensor product of the per-component operators. The per-component ratio
product is wrong: it gives `nan` when a component's `dp[0]` is zero (the factor-2
component for every case with an even `r`), and it gives a finite wrong value for
`r=4165` (`crt_err 1.89`). The exact DP is over all `r` residues.

## 3. The cost

The exact DP is `O(t r)`. At `r=970154`, `t=42`, four samples, that is ~1.6e8 complex
operations, about one second. The CRT would have cost `sum_p = 1464`, 663x less, but it
is invalid. The exact observable is `Theta(r)` for smooth and non-smooth `r` alike.

## 4. The r-circularity

The exact DP needs `r` (the modulus and the frequencies `2^(t-1-j) mod r`). It validates
the dense `p0` at every step, including `r>1e5`, but it cannot replace the dense
sampler: without `r` the DP is undefined. The dense E116 run remains the only r-free
route, at `O(N)` memory. The `r>1e5` recovery in this run is the dense route (4/4 hits,
factors), not the compressed route.

## 5. The wall

```text
1  the exact observable is Theta(r); there is no CRT reduction, even for smooth r.
2  the compressed observable needs r; the dense sampler is r-free but O(N).
3  no poly(log N) order-finding, no RSA break.
```

No jackpot.
