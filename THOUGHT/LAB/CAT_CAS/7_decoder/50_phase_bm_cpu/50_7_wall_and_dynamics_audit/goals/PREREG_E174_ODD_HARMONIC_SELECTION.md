# PREREG E174 - the odd harmonic selects the fold

**Status:** declared before the first E174 capture. E173 showed that the symmetric
sideband-pair difference returns `n*phi mod pi`, so it cannot see a pi flip by
construction. Re-analysis of the E173 captures with a single positive sideband per
channel (`arg(ch0,+n) - arg(ch1,+n)`) recovered the full phase: n=1 and n=3 flipped by
pi, n=2 did not. E174 preregisters that readout.

**Frame:** bridge. It carries the fold family `{phi, phi+pi}` and the harmonic ladder
n=1,2,3. It does not pick a preferred representative.
**Carrier:** audio
**Geometry:** the fold family and the harmonic ladder n=1,2,3
**Repro:** python3 experiments/E174_odd_harmonic_selection.py
**Hardware dependency:** optional

**Construction inputs:** 500 Hz carrier, 25 Hz modulation, beta=2.5; positive
sidebands 525/550/575; the E156 small-order base, a 2047-bit random base, the E172
null, and four fold pairs.

**Verification inputs:** the single-sideband cross-channel phase, the zero-tone
calibration, the inverse residual, the harmonic ladder, and the fold-flip parity.

**Hypothesis:** `r_n = arg(ch0,+n) - arg(ch1,+n)` reads `n*phi` on the full circle. The
public rows read with n=1 and satisfy `r_n = n*r_1`; the inverse cancels. Under
`phi -> phi+pi`, odd n flips by pi and even n does not. The odd harmonic is the
selecting channel.

**Predicted outcome:** the public rows read and restore below 0.2 rad; the harmonic
ladder holds within 0.2 rad; the n=1 and n=3 fold deltas are within 0.2 rad of pi and
the n=2 delta is within 0.2 rad of zero. No order is computed.

## The object

```text
modulus:    2048-bit semiprime, p,q = 1 mod 1024
small:      a = g^(lam/r) mod N, order r=1024
random:     a uniform 2047-bit odd base
null:       uniform random phi in [0,pi)
carrier:    500 Hz, 25 Hz modulation, beta=2.5
window:     0.40 s (10 modulation periods) at t0=0.35 s
read:       r_n = arg(ch0,+n) - arg(ch1,+n); est_n = r_n - zero_n
part A:     est_1 against phi; ladder est_2, est_3 against n*est_1; inverse residual
part B:     x in {0.3,0.8,1.3,1.9}; play x and x+pi; delta_n = r_n(x+pi)-r_n(x)
```

## Tests

```text
T1  the zero tone is detected at all three harmonics.
T2  the small-order phase row is spread (std > 0.5 rad).
T3  the random-base phase row is spread (std > 0.5 rad).
T4  the small depth-1 read error < 0.2 rad.
T5  the random-base depth-1 read error < 0.2 rad.
T6  the null depth-1 read error < 0.2 rad.
T7  the small restoration residual < 0.2 rad.
T8  the random-base restoration residual < 0.2 rad.
T9  the null restoration residual < 0.2 rad.
T10 the three read errors agree within 0.1 rad.
T11 the n=2 ladder holds within 0.2 rad.
T12 the n=3 ladder holds within 0.2 rad.
T13 the n=1 fold delta is within 0.2 rad of pi.
T14 the n=2 fold delta is within 0.2 rad of zero.
T15 the n=3 fold delta is within 0.2 rad of pi.
T16 no jackpot, no general RSA, no poly(log N) claim.
```
