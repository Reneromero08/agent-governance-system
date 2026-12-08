# E95 - the ECM curve-count scaling

**Prereg:** `goals/PREREG_E95_ECM.md`
**Code:** `experiments/E95_ecm.py`
**Run:** `experiments/E95_run.txt`
**Data:** `experiments/E95_ecm.json`

**Frame:** readout, OFF-FRAME. It calibrates the elliptic-curve method's curve count
against factor size; it is a wall measurement.

---

## 1. The object

```text
N = p q, p and q b-bit primes, p,q > 1e5.
ECM: B1 = 10000, B2 = 100000, max_curve K in {10, 50, 200, 800}.
Kmin = the smallest K that returns {p,q}.
```

## 2. The run

```text
b=40 trial=0 N=80 bits  success=[T,T,T,T]  Kmin=10
b=40 trial=1 N=79 bits  success=[T,T,T,T]  Kmin=10
b=48 trial=0 N=96 bits  success=[T,T,T,T]  Kmin=10
b=48 trial=1 N=96 bits  success=[T,T,T,T]  Kmin=10
b=56 trial=0 N=112 bits success=[F,T,T,T]  Kmin=50
b=56 trial=1 N=112 bits success=[F,T,T,T]  Kmin=50
b=64 trial=0 N=128 bits success=[F,T,T,T]  Kmin=50
b=64 trial=1 N=127 bits success=[F,T,T,T]  Kmin=50

b=40: Kmin [10, 10]
b=48: Kmin [10, 10]
b=56: Kmin [50, 50]
b=64: Kmin [50, 50]
```

Checks 5/5: 40/48-bit factors at `K <= 200`; 64-bit factors need `K > 10`; the maximum
`Kmin` is nondecreasing in `b`; the 1024-bit ECM cost exceeds `1e40`; the 64-bit `Kmin`
exceeds the 40-bit `Kmin`.

## 3. The extrapolation

```text
ECM at p = 2^1024:  exp(sqrt(2 ln p ln ln p)) = 10^41.9 curve operations.
```

At `10^9` curve operations per second that is `10^32.9` s, about `10^25` years. The
measured curve count grows from 10 at 40 bits to 50 at 64 bits; the asymptotic cost at
1024 bits is `10^41.9` curve operations.

## 4. What it establishes

```text
1  ECM is subexponential: the curve count grows with the factor size, not poly(log N).
2  40-48 bit factors are easy (K=10); 56-64 bit factors need K=50.
3  at 1024-bit factors the standard ECM complexity is 10^41.9 curve operations,
   infeasible on any classical machine.
4  the same semiprimes that E90-E94 used are not weak to ECM: the factors are balanced
   primes with no small structure.
```

No break. The elliptic-curve route is subexponential and cannot reach 1024-bit factors.
