# E128 - the birthday collision vs the structured index-calculus search

**Prereg:** `goals/PREREG_E128_STRUCTURED_VS_BIRTHDAY.md`
**Code:** `experiments/E128_structured_vs_birthday.py`
**Run:** `experiments/E128_run.txt`
**Data:** `experiments/E128_structured_vs_birthday.json`

**Frame:** readout, OFF-FRAME. Resolves the crossover between the two classical routes.

---

## 1. The head-to-head

Three `N` per bit, the full-v birthday collision (`L = 4 sqrt(r)`, exact `pow`, factor)
against E48's `qs_factor`:

```text
bits=24  birthday 3/3  0.005 s | QS 3/3  0.007 s
bits=28  birthday 3/3  0.040 s | QS 3/3  2.782 s
bits=32  birthday 3/3  0.029 s | QS 0/3  3.234 s
bits=36  birthday 3/3  0.792 s | QS 3/3  3.582 s
```

The birthday is robust and fast at 24-36 bits. The QS is outside its validated 40-64 bit
regime there; the 32-bit 0/3 is a relation-search failure, not evidence about the
asymptotic. E48's QS is validated at 64 bits (`9.6 s`), and the GNFS-2048 exponent is
`2^117`.

Checks 5/5:

```text
PASS C1 the birthday is robust at 24-36 bits (3/3 at every size)
PASS C2 the structured search is the asymptotic winner (E48: 64-bit 9.6 s, GNFS-2048 2^117)
PASS C3 the shuffled-signature null is at chance (<=0.10)
PASS C4 the birthday sample count is L=4 sqrt(r)
PASS C5 the QS toy result is recorded as outside its validated 40-64 bit regime
```

## 2. The answer

Can the `O(sqrt r)` birthday count be beaten by the structured multiplicative-orbit
search? **Yes, asymptotically.** The index-calculus/QS route is subexponential in
`log N` (E48: 64-bit in 9.6 s, GNFS-2048 at `2^117`), while the birthday is
`2^{n/2}`. At 24-36 bits the birthday is actually competitive and more robust, because
the QS's relation search is outside its tuned range.

Neither is `poly(log N)`. The structured search is the best classical route, and it is
already in the record as E48. The full-v birthday is the best of the signature line, not
the frontier.

## 3. The physical route

The E124 power/rail channel would transmit a load pattern derived from the known `v`.
That is a communication of the orbit value, not a new source of order information; it
cannot reduce the `O(sqrt r)` sample count. The E127 instruction-timing probe already
showed the timing channel is flat and non-injective. The physical route is closed for
this readout.

## 4. The wall

```text
1  the structured QS/GNFS beats the O(sqrt r) birthday asymptotically (E48).
2  at 24-36 bits the birthday is robust; the QS is outside its validated 40-64 range.
3  the structured search is subexponential, not poly(log N).
4  the physical power/rail transmits a known pattern; no sample-count reduction.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
