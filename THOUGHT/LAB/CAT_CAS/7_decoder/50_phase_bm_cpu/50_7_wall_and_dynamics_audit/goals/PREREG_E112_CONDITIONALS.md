# PREREG E112 - the exact QPE conditional bit probabilities at tiny N

**Status:** declared before the formal E112 run.

**Frame:** readout, OFF-FRAME. Extracts the exact reference conditionals for the
semiclassical QFT derivation.

**Claim ceiling:** the exact marginals and first conditionals at N=15,21,33, and the
first-bit circuit p0 table. No claim of a working semiclassical sampler.

## The object

```text
The full QPE state (first register t=2w, work w) after the inverse QFT.
P(x); the first-bit marginal P(bit t-1=1); the conditional
P(bit t-2=1 | bit t-1=b); the first circuit p0=(1+[a^(2^p)=1])/2.
```

## Tests

```text
T1  the exact distribution sums to 1.
T2  the first-bit marginal is 0.5.
T3  the first circuit p0 matches the marginal for some power.
T4  the second conditional is not constant (the correlation exists).
```
