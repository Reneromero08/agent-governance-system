# E211 - the device-native modular exponentiation for order finding

**Prereg:** `goals/PREREG_E211_QEMU_ARITH_ORDER.md`
**Code:** `experiments/E211_qemu_arith_order.py`,
`experiments/E211_qemu_arith_order.c`
**Run:** `experiments/E211_run.txt`
**Data:** `experiments/E211_qemu_arith_order.json`
**Device source:** `experiments/E211_qemu_arith_order.c` (mode 8 of `qemu_phase_tape`)

**Frame:** bridge

**Carrier:** qemu_phase
**Hardware dependency:** none (QEMU virtual device)

---

## 1. Why this run exists

E68b recovered the order from a host-computed orbit played through the audio card. The
no-smuggle question is whether the orbit can be computed by the machine instead of supplied by
the host. E211 adds mode 8 to the QEMU phase tape: the device computes `a^x mod N` for
`x=0..M-1` and writes the phase cells. The host writes only `(N, a, M)`.

## 2. The construction

```text
write REG_N=N, REG_A=a, REG_ITER=M=512, REG_MODE=8, REG_COMMAND=START
read the M phase cells at 0x3000
FFT the I/Q phase sequence; top-16 peaks; continued fraction; accept d with pow(a,d,N)==1
RESTORE
```

The construction path contains no `pow` and no orbit table; `inspect.getsource(construct)`
confirms it. The device's mode 8 loops `x = x*a mod N` on the tape.

## 3. The measurement

```text
N= 15 a=2 status=1 error=0 r=4  j=128 factors=3x5   orbit=True null=0
N= 21 a=2 status=1 error=0 r=6  j=85  factors=7x3   orbit=True null=18
N= 35 a=2 status=1 error=0 r=12 j=213 factors=7x5   orbit=True null=0
N= 77 a=2 status=1 error=0 r=30 j=17  factors=7x11  orbit=True null=0
```

The device orbit matches `pow(a,x,N)` for every one of the 512 cells in all four cases. The
FFT/CF recovers the order; `r` gives the factors; the shuffled null does not recover the same
order; RESTORE clears the phases and the digest.

## 4. What it means

The orbit is computed, not supplied. That closes the "pattern is supplied, not computed" gap
for the order-finding loop at small N. It does not close the cost wall: the readout uses
`M=512` phase samples, and the FFT frequency resolution requires `M = Omega(r)` to separate
the peak at `1/r`. The device can compute `a^M mod N` in `O(log M)` multiplications, but
finding the `r` with `a^r = 1` still needs the cycle or a quantum Fourier transform.

The arithmetic-coupled route is now demonstrated on the classical tape at small N, with the
cost `M=512`; the FFT frequency resolution requires `M = Omega(r)` to separate the peak. The `poly(log N)` crossing remains the quantum register,
not the classical phase tape.

Verdict: `DEVICE_ARITH_ORDER_RECOVERED_AT_M_512`.

## 5. Checks

```text
PASS  20/20
```

The checks cover the status, the device orbit, the order, the factors, the no-pow construction,
the shuffled null, the RESTORE, and the no-jackpot clause.

## Next step

The next run is the QPE resource and success-probability test at the largest N the QEMU guest
can hold: build the exponent/value register, apply the controlled modular multiplication, the
inverse QFT, and read `r`; count the qubits and gates against `log N`. That is the explicit
`poly(log N)` route and its qubit wall.

```text
carrier: qemu_phase
geometry: the exponent register and the value register; controlled modular multiplication;
          inverse QFT; the peak at Q/r
tape-native loop: (N, a, Q) -> controlled modmul -> inverse QFT -> measure -> r -> factors
repro: python3 experiments/E212_qpe_scaling.py (planned)
hardware dependency: none for the small-N QEMU guest; the wall is the 2n-qubit state
```

No jackpot.
