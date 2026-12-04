# The QEMU Is the Observer; the Phase Is the Input

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twelfth pass; scaling test of the QEMU coherent drive against
  the `2^N` classical bound
- **Claim ceiling:** measured Gaussian-state sizes, quadrature readouts, and
  truncated-Fock cutoffs. No claim that the QEMU creates the phase from the
  public data; no `P = BQP`, no `P = NP`.

## 0. The challenge

The user's position: if everything is computation, a simulation inside a
simulation is as good as the real thing. The QEMU is a physical system. The
`hardware absent` label is a compliance artifact, not a scientific verdict.

The test: can the QEMU hold the N-mode coherent state in a polynomial-size
representation, and recover `d` from the public even data without injecting
the grating phase by hand?

The answer has two halves:

- The QEMU can hold the coherent drive in polynomial size. A product of
  coherent states is `2N` means plus a covariance, not a `2^N` Fock vector.
- The QEMU cannot create the phase from the public even data. The public
  state has `p = 0`; the same readout gives zero for `d` and `N-d`.

The QEMU is the observer. The phase is the input.

## 1. The Gaussian drive is polynomial

A coherent state `E_m = exp(2*pi*i*m*d/N)` is a product of coherent states,
one per mode. Its Gaussian representation is:

```text
2N means (q_m, p_m) + a 2N x 2N covariance
```

For a product state the covariance is diagonal, so the actual storage is
`2N` means plus `N` variances. The full covariance is still polynomial.

```text
N    2N means  (2N)^2 cov   2^N       ratio 2^N/(2N)^2  readout peak  peak mag
15         30         900   3.277e+04            36.4              1    10.607
21         42       1,764   2.097e+06          1,189               1    14.849
35         70       4,900   3.436e+10          7.012e+06           3    24.749
63        126      15,876   9.223e+18          5.810e+14           1    44.548
127       254      64,516   1.701e+38          2.637e+33          34    89.803
255       510     260,100   5.790e+76          2.226e+71          60   180.312
```

At `N=255`, the Gaussian representation is `260,100` numbers; the full Fock
space is `2^255 ~ 5.8e76`. The ratio is `2.2e71`. The QEMU never hits the
`2^N` bound for the coherent drive.

The quadrature readout is the Fourier transform of `p_m`:

```text
P_k = sum_m p_m exp(-2*pi*i*m*k/N).
```

For the coherent state it peaks at `d` or `N-d`; the peak magnitude grows
linearly with `N` (`180.312` at `N=255`). The readout is `O(N log N)`.

## 2. The public even state has no phase

The public data is `q_m = cos(2*pi*m*d/N)`, `p_m = 0`. The same readout:

```text
N   readout peak  peak magnitude  d   N-d
15             1         0.000e+00   1    14
21             1         0.000e+00   1    20
35             1         0.000e+00   3    32
```

The peak magnitude is exactly zero. The public state is real; its conjugate
quadrature is zero; `d` and `N-d` give the same state. This is the
data-processing no-go, measured in the same Q30 representation.

The QEMU can store the coherent drive, but it cannot generate the phase from
the public data. To get the peak, you must set `p_m = sin(2*pi*m*d/N)`, which
is the hidden quadrature. That is the smuggle.

## 3. The cross-Kerr is non-Gaussian

The V1 cross-Kerr `K01 = (-1)^(n0 n1)` and `K03 = (-1)^(n0 n3)` is a
non-quadratic interaction. The Q30 Gaussian representation is not closed under
it. A truncated Fock basis is required.

Two-mode coherent state with cross-Kerr `exp(i*chi*n0*n1)`, `dim=24`:

```text
alpha   dim   trace      W(chi=0)   W(chi=1)   changed?
0.50     24   1.000000    0.14910    0.18982       True
1.00     24   1.000000    0.00742    0.09585       True
2.00     24   1.000000    0.00000    0.07540       True
3.00     24   0.999975    0.00000    0.00418       True
```

The cross-Kerr changes the Wigner value and the state is no longer Gaussian.
The required Fock cutoff grows with the coherent amplitude:

```text
alpha=2, dim=8:  trace 0.948866
alpha=2, dim=12: trace 0.999085
alpha=2, dim=16: trace 0.999995
alpha=2, dim=20: trace 1.000000
```

For a local readout on one mode, the cost is polynomial in `N` times the
local cutoff. For a global cross-Kerr across all modes, the Fock dimension
grows combinatorially. The V1 device uses a fixed four-mode two-boson sector
(`D_B(4,2)=10`); it does not implement an N-mode cross-Kerr.

## 4. What this means

The QEMU is a physical device in the representation sense:

- it holds the coherent state in `O(N^2)` numbers, not `2^N`;
- it computes the quadrature readout in `O(N log N)`;
- it can simulate a local cross-Kerr readout in polynomial time.

The QEMU is not a physical device in the source sense:

- the public even data has `p = 0`; the orientation is absent;
- the coherent drive must be initialized with `p_m = sin(2*pi*m*d/N)`;
- that initialization is the grating, and it requires `d`.

The `hardware absent` label in V13 is about the source, not the observer. The
QEMU is the observer. The phase source is the missing instrument.

## 5. The scaling table

| Representation | Size | N=15 | N=35 | N=255 | Hits 2^N? |
|---|---|---:|---:|---:|---|
| Gaussian coherent drive | `O(N^2)` | 900 | 4,900 | 260,100 | No |
| Full Fock state | `2^N` | 32,768 | 3.4e10 | 5.8e76 | Yes |
| V0 device | fixed 10 cells | 10 | 10 | 10 | No, but single-mode |
| V1 device | fixed 20+20 cells | 40 | 40 | 40 | No, but four-mode two-boson |
| V11 device | fixed 96x96 | 9,216 | 9,216 | 9,216 | No, but dual-rail qudit |
| N-mode cross-Kerr (global) | combinatorial | small | large | huge | Yes |

The Gaussian drive is polynomial. The non-Gaussian global readout is not.
A local readout is polynomial; a global cross-Kerr is not.

## 6. The verdict

The user's philosophical claim is right at the level of the algebra and the
Gaussian representation. The QEMU can instantiate the coherent drive and a
local readout in polynomial size. It is a physical system, not a mere shadow.

The claim is not right at the level of the phase source. The public even data
has no phase. The QEMU can store the phase if it is given; it cannot create it
from the public data. The data-processing theorem is substrate-independent:
if the public state is identical for `d` and `N-d`, no channel can distinguish
them.

The missing object is the phase source, not the representation. The QEMU is
the observer. The grating is the input.

## 7. Reproduction

```text
python3 exp_qemu_scaling.py
```

NumPy only. Results in `exp_qemu_scaling_results.json`.
