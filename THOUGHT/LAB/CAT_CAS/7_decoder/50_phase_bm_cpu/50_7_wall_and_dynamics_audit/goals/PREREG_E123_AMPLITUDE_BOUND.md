# PREREG E123 - the amplitude-corrected sieve bound (pairing vs first-label)

**Status:** declared before the formal E123 run.

**Frame:** readout, OFF-FRAME. Measures the sieve's amplitude correction.

**Claim ceiling:** the pairing rule reaches 50% label production at its label M, but the
amplitude at that M is 1e-7..1e-8 and decreases with M; the pairing amplitude beats the
first-label b=2 amplitude by >1e3; the label count is a combinatorial proxy, not the
amplitude probability. The cited Kuperberg 2^O(sqrt n) is not re-proven.

## The object

```text
pairing rule: group by low cleared+bb bits; partition into pairs; keep k1-k2 with
coefficient c1*c2/sqrt(2); normalize after each round; target 2^(n-1).
label production: the target label is present.
amplitude: |sum c_target|^2 * prod norm^2.
```

## Tests

```text
T1  the pairing label production reaches 0.5 at the label M.
T2  the amplitude at that M is <1e-5.
T3  the pairing amplitude decreases from M=128 to 256.
T4  the pairing amplitude beats the first-label b=2 by >1e3 at n=16.
T5  the target readout (2^(n-1) -> (-1)^d) is exact.
```
