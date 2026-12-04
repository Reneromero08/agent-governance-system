# PREREG E218 - the Kloosterman pre-fold phase channel

**Status:** declared before the E218 run. The idea comes from the Gemini 4 Neon consultation.

**Frame:** readout

**OFF-FRAME:** a statistical channel test. It resolves a matched-filter statistic at the true
order; it does not carry a family.

**Carrier:** software_orbit
**Geometry:** the public phase `z=exp(2 pi i (k y + c y^-1)/N)` with `y=a^x mod N`, `k=2`,
`c=1`, `M=(ceil(log2 N))^3` random exponents; the matched filter at `1/r`; the permutation
null
**Repro:** python3 experiments/E218_kloosterman.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** `N`, `a=2`, `M`, `k=2`, `c=1`, the seed, and the random public
exponents. No order and no factor enter the construction.

**Verification inputs:** the true order `r`, the matched filter at `1/r`, the permutation
null, the z-score and p-value, the imaginary variance, the even gap, the 24-bit null, and the
no-jackpot clause.

**Hypothesis:** the Kloosterman phase breaks the `d <-> N-d` even symmetry and populates the
quadrature. At small N with `M/r > 1` the matched filter is live (at least 3 of 6 at `z>=2`
and `p<0.05`). At 24-bit semiprimes with `M=(log2 N)^3` and `M/r < 0.01`, the matched filter
is null (`z<2`, `p>0.05`). The channel scales as `sqrt(M/r)`: it is the `O(r)` readout, not a
`poly(log N)` crossing.

**Predicted outcome:** the small-N channel is live; the 24-bit cases are null; the phase is
not even; the quadrature variance is around 0.3-0.9.

**Falsification:** the small-N channel is null (no live case), or the 24-bit cases are live
(`z>=2` or `p<=0.05`), or the phase is even (the mean `|z-zneg|` below 0.5), or the
quadrature is not populated.

## Tests

```text
T1  the construction contains no order.
T2  the phase is not even: the mean |z-zneg| is above 0.5.
T3  the quadrature is populated: ImVar above 0.1.
T4  the small-N channel is live: at least 3 of 6 at z>=2 and p<0.05.
T5  the 24-bit M=poly(log N) cases are null: z<2 and p>0.05.
T6  the scaling split is M/r>1 at small N and M/r<0.01 at 24 bits.
T7  no general RSA break; the channel is O(r), not poly(log N).
```
