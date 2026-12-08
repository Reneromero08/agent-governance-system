# E90 - the RSA-2048-shaped sampled QFT

**Prereg:** `goals/PREREG_E90_RSA2048_QFT.md`
**Code:** `experiments/e90_rsa2048_qft.c` (C, GMP, OpenMP, 24 threads)
**Verifier:** `experiments/verify_e90.py` (independent Python replay)
**Run:** `experiments/E90_run.txt`
**Replay:** `experiments/E90_verify.json`

**Claim ceiling:** conditional on the eigenphase `c/r`, the sampled QFT recovers a
2047-bit order and a 1024-bit factor at `T = 4096`; the classical orbit-derived bit
stream does not. The phase source is the wall. No break.

---

## 1. What E87 and E89 got wrong

E87 never reached the reconstruction. E89 (the compiled attempt) exposed three defects:

```text
1  the q loop: q = 4r+1 was bumped by 2 until prime, so q-1 was not 4r. The order
   computed from the divisors of 4r was wrong: it printed 4097 bits, above 2^2048.
2  the bit assembly: k = 2^(T-1-j) with x = (x<<1)|bit reverses the binary expansion
   of c/r. The correct Kitaev bit is b_j = [2^j c mod r > r/2], MSB-first.
3  the convergent loop: it tried every multiple of every denominator up to N, an
   unbounded loop of order 2^2048.
```

The scale law was also wrong in the prereg. The continued-fraction lemma needs

```text
|x/2^T - c/r| < 1/(2 r^2)
```

so for an `n`-bit order, `T > 2 log2 r`. A 2048-bit order needs `T = 4096`; `T = 2048`
recovers only about 1024-bit orders. E87's `T1` and `P1` are withdrawn.

## 2. The corrected construction

```text
R1, R2   1023-bit primes with p = 2 R1 + 1 and q = 2 R2 + 1 both prime.
N        p q, 2048 bits.
a        a base with ord_p(a) = R1 (odd) and ord_q(a) = 2 R2 (even).
r        2 R1 R2, 2047 bits; r < N; pow(a, r, N) = 1.
c        uniform with gcd(c, r) = 1.
x        floor(2^4096 c / r), from b_j = [2^j c mod r > r/2], j = 0..4095.
factor   gcd(a^(r/2) - 1, N) = p (the odd-order component).
```

The safe primes and the base are found with 24 OpenMP threads; the two 1023-bit
searches take about one second total. The QFT bits are 4096 doublings of a 2047-bit
remainder. The continued fraction is single-threaded and takes about 2.3 s.

## 3. The run

```text
E90  RSA-2048-SHAPED SAMPLED QFT (C/GMP/OpenMP)
threads 24
R1 1023 bits; R2 1023 bits; p 1024; q 1024; N 2048
order r 2047 bits; r<N 1; pow(a,r,N)=1 1
T 4096; phase bits 4096; convergent tests 1218
order recovered 1; match 1
control T=2048 fails 1 (convergents tested 1209)
control orbit-MSB fails 1 (convergents tested 1191)
factor ok 1; factor 1024 bits; cofactor 1024 bits; product==N 1; both prime 1
2^2048 state materialized 0; stored integers ~4*2048 bits
time: primes 0.78 s, base/order 0.00 s, bits 0.00 s, CF 2.37 s, total 6.03 s
```

A second run gave `N 2047 bits`, `r 2046 bits`, the same pass, in 4.8 s; the
table below is the 2048-bit run. The full `N`, `a`, `r`, `c`, `x`, factor and cofactor
are in `E90_run.txt`.

## 4. The independent replay

`verify_e90.py` parses the run and replays the arithmetic without trusting the C
program's own checks:

```text
E90 independent replay
  N 2048 bits; factors 1024/1024 bits
  r 2047 bits; x 4096 bits; c 2046 bits
  CF tests 1218; T=2048 control tests 1209; orbit-MSB control tests 1191
  gcd(a^(r/2)-1,N) 1024 bits; gcd(a^(r/2)+1,N) 1024 bits
  PASS  V1 product
  PASS  V1 factors prime
  PASS  V1 bit sizes
  PASS  V2 r=(p-1)(q-1)/2
  PASS  V2 r bits and bound
  PASS  V3 pow(a,r,N)=1
  PASS  V4 x=floor(2^T c/r)
  PASS  V5 CF returns r
  PASS  V5 CF returns order
  PASS  V6 gcd factor
  PASS  V7 T=2048 control fails
  PASS  V8 orbit-MSB control fails
  PASS  12/12
```

## 5. The controls are the point

```text
control A   the same phase at T = 2048 does not recover the 2047-bit order.
            The 2n law is confirmed at full scale.
control B   the classical MSB stream [c 2^j mod N > N/2], which is computable without
            r, does not recover the order. The phase must be the eigenphase c/r.
```

Control B is the null that kills the tempting shortcut: reading bits off the orbit
`c 2^j mod N` does not carry the order. The eigenphase is the Fourier transform of the
orbit superposition; the MSB stream is not.

## 6. What this does and does not establish

```text
ESTABLISHED   the post-processing at RSA-2048 scale: 4096 eigenphase bits, continued
              fraction, 2047-bit order, 1024-bit factor, seconds, 2^2048 not stored.
NOT ESTABLISHED  the eigenphase itself. The run generates x from the known r. A real
              run needs the orbit superposition, r ~ 2^2048 amplitudes, against the
              tape's 2^20 cells. The quantum QPE is the O(T) source.
```

The chain is closed conditionally. The missing input is the phase, which is the same
even/odd information the 50.14 projection cannot see: the orbit set is invariant under
`j -> -j`, and the phase `c/r` is the orientation that the set does not carry.

No break.
