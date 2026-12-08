# PREREG E74 - the tape at N=1024-65536: gate QPE and ACZ

**Status:** declared before the E74 run.

**Claim ceiling:** the tape work and Gamma at N=1024-8192, and whether the total work is
poly(log N). The tape is the substrate; more bits is the push.

## The object

```text
ACZ      the E23 integer tape, phase k*d mod N, read/uncompute, bit-exact SHA-256;
         N=1024,4096,16384,65536 with d=N/2-1; the adaptive cosine zoom.
QPE      the E39 gate sequence (H, controlled-U^(2^j), inverse QFT) on the state
         vector; N=1024,2048,4096,8192 with a=3, T=w=log2 N.
```

## Tests

```text
T1  the ACZ tape restores bit-exactly after every query.
T2  the ACZ recovers d at every N.
T3  the ACZ Gamma = (N/2)/(3q) and its growth.
T4  the QPE gates recover the order; the inverse restores to < 1e-12.
T5  the QPE Gamma = (N/2)/(T^2+T); the state size 2^(T+w).
T6  the work scaling: the ACZ's posterior is O(N) classical; the QPE's state is
    O(N^2) amplitudes. Neither total is poly(log N).
```

## Predictions

```text
P1  the ACZ tape is bit-exact at every N; the queries are O(log N); Gamma grows with N.
P2  the ACZ posterior is O(N), so the tape route avoids the O(r) grating but not the
    O(N) scan.
P3  the QPE state is 2^(T+w) ~ N^2, so the gate route is not poly(log N).
P4  the general poly(log N) order-finding is not reached by either tape run.
```

## Falsifier

A tape run whose total work (tape plus classical post-processing) is poly(log N) and
recovers the order without the O(r) grating.
