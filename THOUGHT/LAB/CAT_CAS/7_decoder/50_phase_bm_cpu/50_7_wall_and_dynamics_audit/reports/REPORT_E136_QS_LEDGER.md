# E136 - the QS/NFS ledger at 64-72 bits, the 80-bit cap, and the E137 prereg

**Prereg:** `goals/PREREG_E136_QS_LEDGER.md`
**Code:** `experiments/E136_qs_ledger.py`
**Run:** `experiments/E136_run.txt`
**Data:** `experiments/E136_qs_ledger.json`
**New candidate prereg:** `goals/PREREG_E137_REDUCTION_PERIOD.md`

**Frame:** readout, OFF-FRAME. Completes the classical factor ledger.

---

## 1. The QS ledger

One semiprime per size, exact factors, 3-attempt cap, 72-bit prime null:

```text
bits=64 attempt=1 QS=3225212269 3.47s
bits=68 attempt=2 QS=12745273483 15.64s
bits=72 attempt=1 QS=37654123501 21.04s
prime null N=3177387983374715821771: QS=None 21.96s
QS slope 0.325; 80-bit cap extrapolation 128 s
```

Checks 6/6:

```text
PASS C1 the QS finds the exact factor at 64, 68, 72 bits (within 3 attempts)
PASS C2 the 72-bit prime null gives no factor
PASS C3 the exact factors hold
PASS C4 the QS slope is below 1 (subexponential, not poly)
PASS C5 the 80-bit run is capped with the measured slope
PASS C6 the new candidate is pre-registered (E137 reduction period)
```

The 68-bit case needed a second `N`: the E48 QS's fixed scan/relation budget misses some
instances. That is an implementation limit, not a method wall; the retry succeeds.

The ledger is now complete from 40 to 72 bits: E134 (40-48), E135 (52-56), E136 (64-72).
The QS/ECM are the practical methods; the slope is subexponential; the 80-bit cap is
128 s by the measured slope; the NFS-2048 extrapolation is `2^117`.

## 2. The new candidate (pre-registered)

E137: the small-modulus reduction period route. For small primes `p`, compute the period
`d_p` of the sequence `s_x = (a^x mod N) mod p`; test whether the lcm of the `d_p` over
`poly(log N)` small primes equals `r`.

The predicted barrier, declared before the run:

```text
d_p divides both r and p-1.
The lcm over p <= B is the (B+1)-smooth part of r.
The large prime factor P needs a prime p = 1 mod P, i.e., p > P.
So the route is poly only for smooth r; the large factor is not reached.
```

This is outside the E116-E135 families: no trace prefix, no character table, no
signature collision, no ECM/QS. It is a reduction-period observable. The run is the next
step.

## 3. The wall

```text
1  QS factors at 64-72 bits; the 72-bit prime null is clean.
2  the QS slope is 0.325; the 80-bit cap is 128 s; NFS-2048 2^117.
3  the new reduction-period candidate is pre-registered with its barrier.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
