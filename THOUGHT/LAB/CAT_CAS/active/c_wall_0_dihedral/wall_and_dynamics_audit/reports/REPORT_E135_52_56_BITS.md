# E135 - the ECM/QS head-to-head at 52-56 bits and the scaling verdict

**Prereg:** `goals/PREREG_E135_52_56_BITS.md`
**Code:** `experiments/E135_52_56_bits.py`
**Run:** `experiments/E135_run.txt`
**Data:** `experiments/E135_52_56_bits.json`

**Frame:** readout, OFF-FRAME. Extends the factor baseline comparison.

---

## 1. The run

Two semiprimes per size, exact factors, 56-bit prime null:

```text
bits=52 N=3558236153793521  ECM=66319699 0.044s | QS=53652779 0.498s
bits=52 N=3014747340117283  ECM=62700949 0.019s | QS=48081367 7.159s
bits=56 N=32768581516954957 ECM=234382097 0.020s | QS=234382097 0.448s
bits=56 N=37960034079318983 ECM=262621867 0.020s | QS=144542549 8.238s
prime null N=69039105442921123: ECM=None QS=None
combined QS slope 0.298, ECM slope -0.153; class-group slope 0.556;
capped 52/56 class-group extrapolation 240/960 s
```

Checks 6/6:

```text
PASS C1 ECM and QS find the exact factors at 52 and 56 bits
PASS C2 the prime null gives no proper factor
PASS C3 the combined QS slope is below 1 (subexponential, not linear in bits)
PASS C4 the class group is capped and its measured slope 0.556 is cited
PASS C5 the exact factors hold
PASS C6 the 2048-bit extrapolation is not poly
```

## 2. The scaling verdict

The scaling remains subexponential, not `poly(log N)`.

- The ECM is the fastest at 52-56 bits (0.019-0.044 s); its toy slope is negative and
  noisy, and its asymptotic is the ECM subexponential.
- The QS times are 0.45-8.24 s and noisy; the combined 40-56 bit slope is 0.298. That is
  subexponential, not the flat/decreasing curve a `poly(log N)` route would show.
- The class group is `O(sqrt N)` (E134 slope 0.556); its 52/56 bit run would be
  240/960 s by that slope, so it was capped and cited rather than run.
- The 2048-bit extrapolations are ECM/QS `2^117` (GNFS, E48) and class group `2^1024`.

The prime null is clean: ECM and QS return no proper factor on a 56-bit prime.

## 3. The barrier and the next line

At 52-56 bits the ECM is the practical method; the QS is slower and noisier; the class
group is already `O(sqrt N)` and capped. None approaches `poly(log N)`.

The next line is the NFS (E48), the best classical at `2^117`; no `poly(log N)` factor
algorithm is in the record.

## 4. The wall

```text
1  ECM/QS factor at 52-56 bits; exact factors.
2  the 56-bit prime null is clean.
3  the combined QS slope is 0.298; the class-group slope 0.556; subexponential.
4  the 2048-bit extrapolations are ECM/QS 2^117, class group 2^1024.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
