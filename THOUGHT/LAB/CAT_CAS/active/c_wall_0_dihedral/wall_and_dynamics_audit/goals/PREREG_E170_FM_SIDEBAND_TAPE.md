# PREREG E170 - the two-level FM sideband tape

**Status:** declared before the first E170 capture. E169 passed the flat-read gate with
a single 500 Hz tone per capture (read 0.06-0.07 rad). E170 nests the tape one level:
a 500 Hz carrier with a 25 Hz phase modulation, beta=1; the sidebands at 475/525 Hz
carry the data phase.

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families and the sideband fold.

**Hypothesis:** the sideband pair reads the data phase modulo pi. The small-order and
random-base patterns are supplied; the tape reads them; the random null matches the
random base. The sideband read error should be below 0.2 rad.

**Predicted outcome:** the zero FM tone is live; the sideband read error and the
inverse residual are below 0.2 rad for the folded small/large/null patterns. The
two-level FM carrier is established; no order is computed.

## The object

```text
chain:      EVO4 playback hw:1,0 -> HDA line-in hw:2,0, 48 kHz
carrier:    500 Hz; modulation 25 Hz; beta=1
sidebands:  475/525 Hz; data phase +/- phi
read:       0.4 s lock-in at both sidebands; zero calibration; phi mod pi
small:      a=15, order 16, phases folded mod pi
large:      a=3, order 64, phases folded mod pi
null:       uniform random phases folded mod pi
```

## Tests

```text
T1  the zero FM tone is detected.
T2  the small-order sideband read error < 0.2 rad.
T3  the large sideband read error < 0.2 rad.
T4  the null sideband read error < 0.2 rad.
T5  the small restoration residual < 0.2 rad.
T6  the large restoration residual < 0.2 rad.
T7  the null restoration residual < 0.2 rad.
T8  the three read errors agree within 0.1 rad.
T9  no jackpot, no general RSA, no poly(log N) claim.
```
