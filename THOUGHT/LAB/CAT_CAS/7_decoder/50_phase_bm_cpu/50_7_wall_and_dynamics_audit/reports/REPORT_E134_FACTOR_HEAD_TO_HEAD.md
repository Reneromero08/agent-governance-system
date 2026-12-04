# E134 - the ECM / QS / class-group head-to-head at 40-48 bits

**Prereg:** `goals/PREREG_E134_FACTOR_HEAD_TO_HEAD.md`
**Code:** `experiments/E134_factor_head_to_head.py`
**Run:** `experiments/E134_run.txt`
**Data:** `experiments/E134_factor_head_to_head.json`

**Frame:** readout, OFF-FRAME. Compares the direct factor baselines at larger toy N.

---

## 1. The head-to-head

Two semiprimes per size, exact factors, prime null:

```text
bits=40 N=736028710861  ECM=948707 0.24s | QS=775823 0.71s | CG=775823 2.29s
bits=40 N=631942163561  ECM=858931 0.09s | QS=858931 0.01s | CG=735731 2.92s
bits=44 N=6039948375431 ECM=2722337 0.07s | QS=2218663 0.28s | CG=2218663 18.2s
bits=44 N=10386181825339 ECM=3847237 0.02s | QS=3847237 0.08s | CG=2699647 10.8s
bits=48 N=149757007732259 ECM=9243781 0.06s | QS=16200839 2.52s | CG=9243781 52.5s
bits=48 N=170103910874309 ECM=10898179 0.02s | QS=15608471 0.41s | CG=10898179 58.1s
prime null N=842137900817: ECM=None QS=None CG=None
slopes log2(time) vs bits: ECM -0.254 QS 0.424 CG 0.552
```

Checks 6/6:

```text
PASS C1 all three methods find a proper factor at every size
PASS C2 the exact factors hold (N % f == 0 and f in {p,q})
PASS C3 ECM and QS are faster than the class group at the largest size
PASS C4 the class-group slope is 0.5 +- 0.15 (O(sqrt N))
PASS C5 the prime null gives no proper factor
PASS C6 the extrapolation is not poly
```

## 2. What it means

At 40-48 bits, ECM and QS are the practical routes; the class group is 50x slower at
48 bits and its slope is 0.552, the `O(sqrt N)` law. The ECM times are small and noisy
at these sizes (the asymptotic is the ECM subexponential); the QS slope is 0.424.

The prime null is clean: ECM, QS, and the class group all return no proper factor on a
prime modulus.

The 2048-bit extrapolations are ECM/QS `2^117` (the GNFS exponent, E48) and class group
`2^1024`. None is `poly(log N)`.

## 3. The barrier and the next line

The class group is `O(sqrt N)`, the ECM/QS are subexponential, and the GNFS is the best
classical at `2^117`. The head-to-head confirms the ordering: ECM/QS first, class group
last, no poly route.

The next line is the NFS (E48), the best classical. No `poly(log N)` factor algorithm is
in the record.

## 4. The wall

```text
1  ECM and QS find the factors at 40-48 bits; the class group is O(sqrt N).
2  the class-group slope is 0.552; the exact factors hold.
3  the prime null is clean.
4  the 2048-bit extrapolations are ECM/QS 2^117, class group 2^1024.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
