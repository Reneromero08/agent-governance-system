# E102 - the tape-native order search on a^r = 1 mod N

**Prereg:** `goals/PREREG_E102_ORDER_SEARCH.md`
**Code:** `experiments/E102_order_search.py`
**Run:** `experiments/E102_run.txt`
**Data:** `experiments/E102_order_search.json`

**Frame:** readout, OFF-FRAME. It measures the self-seeded order search on the tape; it
is a wall measurement.

---

## 1. The object

```text
N, a. R = bitlength(N). Candidate cand is R bits, kept on the E23 tape (one cell per bit).
Each try: draw a fresh R-bit candidate, apply the XOR difference as recorded tape flips,
check a^cand = 1 mod N. A hit is a multiple of the order; gcd(a^(cand/2) +/- 1, N) may
factor N. After the result, uncompute the flips and restore the exact digest.
```

## 2. The run

```text
N=   15 a=2 R= 4 r=    4 median_tries=     7 tries/r=  1.75 factor=True restore=True
N=   21 a=2 R= 5 r=    6 median_tries=     6 tries/r=  1.00 factor=True restore=True
N=   33 a=5 R= 6 r=   10 median_tries=    24 tries/r=  2.40 factor=True restore=True
N=   35 a=2 R= 6 r=   12 median_tries=    14 tries/r=  1.17 factor=True restore=True
N=  143 a=2 R= 8 r=   60 median_tries=    45 tries/r=  0.75 factor=True restore=True
N=  323 a=2 R= 9 r=   72 median_tries=    47 tries/r=  0.65 factor=True restore=True
N=  667 a=2 R=10 r=  308 median_tries=   164 tries/r=  0.53 factor=True restore=True
N=  899 a=2 R=10 r=  140 median_tries=   600 tries/r=  4.29 factor=True restore=True
N= 1763 a=2 R=11 r=  140 median_tries=    83 tries/r=  0.59 factor=True restore=True
N= 3599 a=2 R=12 r= 1740 median_tries=  3736 tries/r=  2.15 factor=True restore=True
N=10403 a=2 R=14 r= 5100 median_tries=  5431 tries/r=  1.06 factor=True restore=True

log-log slope median tries vs N = 0.9751; tries/r = [1.75,1.00,2.40,1.17,0.75,
0.65,0.53,4.29,0.59,2.15,1.06]
```

Checks 6/6: the search finds a multiple for every N; a nontrivial factor follows; every
tape restores bit-exactly (55/55); the median tries scale as N (slope 0.9751);
`tries/r` is O(1); the order search is O(N).

`N=33` with base 2 is a bad base: every multiple gives `2^(m/2) = -1` or `1`, so the gcd
is trivial. The standard retry (base 5) factors it; the experiment uses that case.

## 3. What it establishes

```text
1  the order search finds a multiple of r in ~r tries: the density of multiples of r
   in [1,2^R) is 1/r.
2  the median tries scale as N (slope 0.9751); tries/r is O(1).
3  the factor follows after the standard gcd, with the bad-base retry.
4  the tape restores bit-exactly on every trial.
5  the classical order search is O(N) = O(2^n), not poly(log N). The quantum QPE /
   Kitaev source is O(log N) measurements; that is the gap.
```

The tape-native loop is real. The search is the wall: O(N), slope 0.9751, no poly(log N).
