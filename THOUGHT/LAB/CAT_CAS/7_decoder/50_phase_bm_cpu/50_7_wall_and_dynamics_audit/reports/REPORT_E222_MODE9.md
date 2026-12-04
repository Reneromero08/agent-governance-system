# REPORT E222 - qemu_phase_tape mode 9, the 4098-logical dirty-ancilla QPE

**Frame:** readout

**OFF-FRAME:** verifies a fixed reversible construction and an error budget. No factoring
break is claimed. The n=2048 arithmetic is sampled; the 2^4098 amplitude evolution is not
simulated.

## What was built

`experiments/E222_qemu_mode9_ft_qpe.py` verifies the mode 9 algorithmic core:

```text
tape        x[n], y[n], 2 dirty ancilla bits, 2n+2 total
multiplier  M_a: (x,y) -> (x, y + a*x mod N), inverse (x, y - a*x mod N)
hash        SHA-256 over the packed x, y, ancilla before and after the round trip
model       schoolbook Toffoli count t * 2n^2 and the k_m=5 windowed estimate
EH          continued-fraction post-processing at t=n and t=1.5n
budget      Stim rotated surface code d=3..11 at p=0.001 with a pymatching MWPM decoder
trace       E222_mode9_trace.json, the mode 9 register contract for the C device
```

## Arithmetic and restoration

```text
n=16    2000 samples  exact 1.0000  restored 1.0000  ancilla 1.0000
n=64    1000 samples  exact 1.0000  restored 1.0000  ancilla 1.0000
n=256    400 samples  exact 1.0000  restored 1.0000  ancilla 1.0000
n=2048   100 samples  exact 1.0000  restored 1.0000  ancilla 1.0000
```

The 2048-bit case runs on a synthetic odd modulus; the smaller cases use real semiprimes.
The word-level multiplier is exact and its inverse restores the packed tape hash. The
ancilla check is a semantic contract at this level; the gate-level restoration is the C
device's job in mode 9, not yet written.

## Toffoli budget

```text
schoolbook   t * 2n^2 = 3072 * 2 * 2048^2 = 2.577e10
windowed     /k_m=5 estimate             = 5.154e9
Design A     3.0e10   schoolbook fits
Design B     3.0e9    windowed estimate does not fit
```

The schoolbook model is inside Design A. It is a model, not a Clifford+T synthesis; the
windowed estimate still exceeds Design B by 1.7x, so Design B needs a better multiplier or
cultivation, not just the window.

## Ekera-Hastad post-processing: the feed-forward is the missing piece

```text
n=24  t=n   recover 0.000   t=1.5n recover 0.490
n=32  t=n   recover 0.000   t=1.5n recover 0.010
n=40  t=n   recover 0.000   t=1.5n recover 0.000
null 0.000 at every size
```

The 1.5n post-processing alone recovers the order at 24 bits half the time and collapses
above that. This is expected: without the classical feed-forward, the multiplier
`r / q = gcd(j, r)` is not bounded, and continued fractions alone cannot recover the order.
The harness does not claim the Ekera-Hastad circuit works. The next build is the feed-forward
controller, not another post-processing variant.

## Stim error budget, with the decoder correction

The first pass counted raw observable flips and produced a rising error rate, which is
wrong: that is the physical error, not the decoded logical error. With a pymatching MWPM
decoder on the detector error model:

```text
p=0.001, 100k shots
d=3    85 errors   p_L 8.5e-4
d=5    17 errors   p_L 1.7e-4
d=7     1 error    p_L 1.0e-5
d=9     0 errors
d=11    0 errors
fit p_L(d=29) = 6.96e-13
```

The extrapolation is 700x above the 1e-15 target. At p=0.001, d=29 does not close Design A's
error budget; the slope needs to steepen, which means a lower physical error rate or a larger
distance. This is a real constraint on the 13.14M physical design, not a sampling artifact.

### p=5e-4 budget

The direct p=5e-4 run is shot-limited:

```text
d=3   16/100000  p_L 1.6e-4
d=5    4/100000  p_L 4.0e-5
d=7,9,11        0/100000
```

The scaling is pinned at p=0.002, where every distance has counts (50k shots):

```text
d=3  150  p_L 3.0e-3
d=5   49  p_L 9.8e-4
d=7   14  p_L 2.8e-4
d=9    6  p_L 1.2e-4
fit  slope -0.545 per d, lambda 0.580, p_th 0.00595
```

Mapping the standard sub-threshold form `p_L = A (p/p_th)^((d+1)/2)` to p=5e-4 and d=29 gives
`1.86e-18`, below the 1e-15 target by about 500x. This is a model-mapped budget anchored on
measured p=0.002 data, not a direct d=29 simulation. The p=0.001 point remains above target;
p=5e-4 is the first measured setting that maps below it.

## Mode 9 device: implemented and qtest-verified

The C device now has mode 9: modulus limbs in the phase area, `x/y/ancilla` in a 4098-byte
tape at `BAR+0x500000`, `CMD_M9_MUL=3` and `CMD_M9_INV=4`, `REG_FIXED` as the restoration
flag, and a SHA-256 checkpoint over the tape and modulus. Source:
`experiments/hw/qemu-phase-tape-mode9.c` and `qemu-phase-tape-m9.h`. The standalone limb test
matches Python big-int vectors at n=16/64/256/2048 (4/4).

QEMU qtest, q35, BAR at 0xfe000000:

```text
BAR mask 0xff800000, MAGIC 0x54505431
n=16    x=1234 y=5678:   mul y=9380 = (y+3x) mod 10403, restore fixed=1 error=0
n=16    x=10000 y=10000: mul y=8791,                     restore fixed=1 error=0
n=2048  x=N/3 y=N/5, N=2^2048-159:  mul PASS,            restore fixed=1 error=0
```

The n=2048 case writes 64 modulus limbs and 4098 tape bytes over the BAR and runs the exact
limb multiply inside the device. The mode 9 trace contract is satisfied end to end. The
qtest driver is `experiments/E222_mode9_qtest.py`.

## Mode 9 upgrades A and B

A, the full 2048-bit `c_s` multiplier: `c` limbs live at `BAR+0x3200`, `CMD_M9_MULC=6`
calls `m9_mul_mod`, and the mode 9 digest now covers `c`. The qtest computes
`(y + c*x) mod N` exactly and flips bit 2047 of `c`; the result moves by
`+-2^2047 * x mod N`, proving the top limb is active.

B, `CMD_M9_SWAP=5`: the in-place step `|x>|0> -> |c*x>|0>` is
`MULC(c) -> SWAP -> INVC(c^-1)`. The qtest sees `x_out = c*x`, `y_out = 0` across all
2048 bytes, and the wrong-inverse control (`c^-1 xor 1`) leaves `y != 0`, so `y` is
uncomputed by subtraction, not cleared.

C, the bit-level dirty-ancilla adder, and the 3084-step trajectory remain.

## The 3084-step trajectory and the reverse checkpoint

`CMD_M9_TRAJ=8` runs `L1=m+l=2054` phase-1 steps with `c=g2^(2^s)`, squaring `g2` and
`g2^-1` each step, then `L2=l=1030` phase-2 steps with `c=x^(-2^s)`, squaring `x^-1` and
`x`. With all controls one, the final value is `g2^(2^L1-1) * x^(-(2^L2-1)) mod N`.
`CMD_M9_TRAJ_REV=9` runs the inverse sequence and compares the digest.

qtest at n=2048, `N=2^2048-159`, `g=3`:

```text
forward  steps=3084  x == g2^(2^2054-1) * x^(-(2^1030-1)) mod N   y=0  1.9 s
reverse  steps=3084  x=1  y=0  fixed=1  error=0
```

The forward value matches Python big integers exactly at 2048 bits, `y` is zero after every
in-place step, and the reverse restores the tape to the pre-forward digest. The
SHA-256 checkpoint closes.

C, the bit-level dirty-ancilla adder, remains.

## Upgrade C: the bit-level Cuccaro adder

`CMD_M9_BITADD=10` runs the Cuccaro MAJ/UMA chain directly on `s->m9[0..4097]`: the
constant bits from `BAR+0x3200`, the y bits, carry in `m9[2n]`, overflow XORed into
`m9[2n+1]`, `2n` CCX and the carry toggles in `REG_ITER`. The sabotage command
`CMD_M9_BITADD_SAB=11` skips the final UMA.

qtest at n=2048, all four ancilla states:

```text
anc=0..3  y_out = (y + c + anc0) mod 2^2048   exact
          anc restored (anc0 in, anc1 xor carryout)
          CCX = 4096 = 2n, carry toggles = 2018
sabotage  error=3, status=2
```

The adder primitive is real: the ancilla bits are used, toggled mid-chain, and restored,
and the sabotage is detectable. The full dirty-independent modular adder is not yet there;
this version takes `anc0` as a carry-in, so the sum depends on it.

The cost model says why the trajectory cannot simply be rerun on the schoolbook bit-level
multiplier: `3084 * 2 * 2n^2 = 5.17e10` Toffolis, 1.72x over Design A (3.0e10). A windowed
multiplier at `k_m=5` gives `1.03e10`, under Design A. The order is therefore windowing,
then the modular dirty-independent adder, then the trajectory on the bit-level path.

## Verdict

The mode 9 device is implemented in `qemu-phase-tape.c` and verified end to end by qtest at
n=16 and n=2048: exact multiply, wrap case, and byte restoration with `fixed=1`. Upgrades A
(full 2048-bit `c_s`) and B (in-place SWAP step) pass their controls. The p=5e-4 budget maps
to `1.86e-18` at d=29, below the 1e-15 target, on measured p=0.002 scaling. Upgrade C (the bit-level dirty-ancilla adder) remains; the 3084-step forward and reverse
trajectory passes at n=2048. No general RSA break is claimed.

## Next step

carrier: phase_cavity
geometry: the bit-level reversible dirty-ancilla adder on `s->m9[0..4097]` with
`anc_toggles > 0`, replacing the word-level limb loop in the verified 3084-step trajectory
tape-native loop: load the 64-limb `c_s`, run MULC/SWAP/INVC, count the executed CCX gates,
restore the tape and the ancilla
repro: python3 experiments/E222_qemu_mode9_ft_qpe.py
hardware dependency: none (QEMU mode 9 device verified; host CPU)
