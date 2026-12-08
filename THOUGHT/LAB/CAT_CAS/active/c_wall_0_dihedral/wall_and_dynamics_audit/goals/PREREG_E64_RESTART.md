# PREREG E64 - the restarted adaptive cosine zoom (RACZ)

**Status:** declared before the E64 run. Predictions are fixed here; the run does not
tune them.

**Claim ceiling:** a conditional algorithmic re-encoding of the 50.14 fixed point on a
tunable-frequency cosine oracle. Not a physical demonstration, not the orientation bit,
not a general RSA break.

## The failure E64 fixes

E63 at n=14 had one catastrophic miss (error 386, 1/20): the 99.9% zoom interval lost
`d` on a wrong mode. A margin cannot fix a wrong mode. Independent restarts can: if one
run loses `d`, another run's candidate is still in the pool, and the pooled likelihood
selects it.

## The candidate

```text
R = 4 independent ACZ runs, same parameters as E63:
    B = 256, Q = 32, 0.05%..99.95% interval, local window est +- 40.
Pool every query (k, b) from the four runs.
Score each returned candidate c by  sum log((1 + b cos(2 pi k c / N)) / 2)
over the pooled queries; return the argmax.
```

The work is `4*(B*q1 + 81*q2) + O(R*T) = O(log N)`; the queries are 4x E63, still
`O(log N)`.

## Predictions

```text
P1  exact recovery 100% over 50/50/50/30/20 trials at n = 8,10,12,14,16 (200 trials).
    Any miss falsifies.
P2  the median query count is <= 256n; the log-log slope vs n is <= 2.
P3  the first-run control (no selection) has at least one miss across the 200 trials;
    the selection has zero.
P4  the edge d = N/2 - 1 recovers; the reflected secret N-d returns the lower d.
P5  whenever the true d is among the four candidates, the pooled likelihood selects it
    (zero selection errors).
```

## Controls

```text
first run       the first ACZ candidate, no selection; the E63 failure mode.
fixed random    the E63b construction-budget MAP work, for the ratio.
orientation     N-d under the lower-half prior must return the reflection.
edge            d = N/2 - 1.
```

## Falsifiers

```text
P1 fails on any miss.
P2 fails if the median is > 256n or the slope is > 2.
P3 fails if the first-run control has no miss (the restart's value is unmeasured).
P5 fails if the selection picks a wrong candidate when d is present.
```
