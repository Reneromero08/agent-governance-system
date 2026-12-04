# PREREG E125 - order finding from the period of the modular-exponentiation signature

**Status:** declared before the formal E125 run.

**Frame:** readout, OFF-FRAME. A new physical observable line.

**Claim ceiling:** the autocorrelation of the Hamming-weight power proxy recovers the
trace period at zero and moderate noise, the shuffled null is at chance, the recovered
period verifies by pow and yields a factor, and the sample cost is O(r). Not poly(log N).

## The object

```text
v_x = a^x mod N, periodic with period r.
trace_x = popcount(v_x) + sigma * N(0,1)   (the power proxy).
autocorrelation peak lag -> candidate r; divisors checked by pow(a,d,N)=1.
null: shuffled trace.
```

## Tests

```text
T1  at zero noise the period is recovered (>=0.95).
T2  at sigma=1 the period is still recovered (>=0.80).
T3  the shuffled null is at chance (<=0.10).
T4  the exact pow verification and factor hold.
T5  the sample cost is O(r) (L=4r), not poly(log N).
```
