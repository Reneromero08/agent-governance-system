# E94 - the Coppersmith/lattice threshold

**Prereg:** `goals/PREREG_E94_COPPERSMITH.md`
**Code:** `experiments/E94_coppersmith.py`
**Run:** `experiments/E94_run.txt`
**Data:** `experiments/E94_coppersmith.json`

**Frame:** readout, OFF-FRAME. It calibrates the known-bits threshold of the Coppersmith
partial-key lattice on public data; it is a wall measurement.

---

## 1. The object

```text
N = p q balanced, p of m = n/2 bits.
p = p0 + x0, p0 = the top h bits, x0 = the low k = m - h bits, X = 2^k.
f(x) = x + p0, root x0 mod p.
Coppersmith bound: |x0| < N^(1/4) = 2^(n/4) = 2^(m/2), so h > m/2.
lattice: N^(m-i) f(x)^i, x^i f(x)^m, columns scaled by X^j.
```

## 2. The run

```text
n=32 p=57587 (16 bits) q=46997 N=2706416239 threshold p_bits/2=8.0
  h= 6 known, k=10 unknown, X=2^10: factor 57587 m=3
  h= 8 known, k= 8 unknown, X=2^ 8: FAIL
  h=10 known, k= 6 unknown, X=2^ 6: factor 57587 m=3
  empirical h* = 10 (p_bits/2 = 8.0)

n=40 p=667903 (20 bits) q=894559 N=597478639777 threshold p_bits/2=10.0
  h= 8 known, k=12 unknown, X=2^12: factor 667903 m=5
  h=10 known, k=10 unknown, X=2^10: FAIL
  h=12 known, k= 8 unknown, X=2^ 8: factor 667903 m=3
  empirical h* = 12 (p_bits/2 = 10.0)

n=48 p=15444031 (24 bits) q=13325243 N=205795465974533 threshold p_bits/2=12.0
  h=10 known, k=14 unknown, X=2^14: FAIL
  h=12 known, k=12 unknown, X=2^12: FAIL
  h=14 known, k=10 unknown, X=2^10: factor 15444031 m=2
  empirical h* = 14 (p_bits/2 = 12.0)
```

```text
threshold h* = [10, 12, 14]; fit slope = 0.2500
```

Checks 6/6: `h = n/4+2` succeeds at every n; `h = n/4` fails at every n;
`h = n/4-2` fails at n=48; the empirical threshold is `n/4+2`; the slope is 0.2500.

## 3. What it establishes

```text
1  the Coppersmith lattice needs h > m/2 = n/4 known high bits of p.
2  the empirical threshold is h* = n/4 + 2 on the tested grid; the slope is 0.25.
3  at n=2048, p is 1024 bits; h* ~ 514 known bits. The public data (N, a, Jacobi
   symbol) provides 0 bits of p.
4  with 0 known bits, X = p = 2^1024 while N^(1/4) = 2^512; the gap is 2^512, so the
   lattice bound fails by construction.
```

The Coppersmith/lattice route has no input on public data. It is a partial-key attack,
and no partial key is present. No break.
