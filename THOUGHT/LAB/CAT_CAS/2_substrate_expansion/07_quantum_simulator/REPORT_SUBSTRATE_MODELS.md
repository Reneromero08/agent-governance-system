# Three Substrates: They Store the Phase, They Do Not Create It

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** tenth pass; tests cavity QED, an optical phase-conjugate
  delay line, and a spin-ensemble Hahn echo as physical carriers of the
  off-diagonal phase
- **Claim ceiling:** measured mode overlaps, interference outputs, echo
  amplitudes, and coherence-time requirements. No claim that a physical
  device has been built; no `P = BQP`, no `P = NP`.

## 0. What was asked

The section-generator pass showed that a delay-line self-homodyne can read
the orientation from a coherent state, but the current `.holo` public data is
not coherent. The next question is whether a physical substrate can preserve
the off-diagonal phase at `mu ~ N` with phase precision `1/N`.

Three candidates:

- **K. Cavity QED.** A ring of `N` coupled microwave resonators. Do the
  normal modes match the modular-exponentiation phase? What coherence time is
  required?
- **L. Optical delay line with a phase-conjugate mirror.** Does the PCM act
  as the physical odd observable?
- **M. Spin ensemble / Hahn echo.** Can an NMR-style spin ensemble store the
  grating as a spin-wave coherence and read the orientation with a Hahn echo?

Short answer: all three *store* the phase if it is already there. None
*creates* it from the even public data. The cavity QED is the best storage
substrate; the preparation is still the bottleneck.

## 1. Cavity QED

### K1. The model

A ring of `N` coupled resonators with nearest-neighbor hopping `J`:

```text
H = J * (S + S^T),   S[m, m-1] = 1.
```

The normal modes are Fourier modes. The target state
`E_m = exp(2*pi*i*m*d/N)` is a traveling-wave mode; its mirror `N-d` is the
degenerate partner.

### K2. The public even drive

The public drive is the real standing wave `c_m = cos(2*pi*m*d/N)`. It is an
equal superposition of the two traveling waves:

```text
N=15: |<d|public>|^2 = 0.500000, |<N-d|public>|^2 = 0.500000
N=21: |<d|public>|^2 = 0.500000, |<N-d|public>|^2 = 0.500000
N=35: |<d|public>|^2 = 0.500000, |<N-d|public>|^2 = 0.500000
```

The cavity field built from the public drive has `Im/Re = 0.000e+00` in all
three cases. The public drive excites the degenerate pair equally, so the
field is real and the conjugate quadrature is zero.

### K3. The coherence time

The distinct mode spacing is smallest at the band edge:

```text
N=15: spacing 0.172909, T2_req 5.783,  T2/N^2 0.02570
N=21: spacing 0.088854, T2_req 11.254, T2/N^2 0.02552
N=35: spacing 0.032141, T2_req 31.113, T2/N^2 0.02540
```

The ratio is constant at `1/(4*pi^2) = 0.02533`, so the worst-case coherence
time is

```text
T2_req ~ N^2 / (4*pi^2 * J).
```

For a target `d` near the band center the spacing is `~2*pi*J/N`, so the
typical requirement is `T2 ~ N/(2*pi*J)`. The worst case is quadratic.

### K verdict

| Claim | Status | Evidence |
|---|---|---|
| The cavity preserves the phase | **Yes** | Fourier modes are eigenmodes |
| The public drive selects `d` | **No** | overlap `0.5` on both `d` and `N-d` |
| The public cavity field has the odd quadrature | **No** | `Im/Re = 0` |
| The coherence time is linear in `N` | **No, worst case** | `T2 ~ N^2/(4*pi^2 J)` at the band edge |
| A coherent drive would work | **Yes**, but needs `d` | the drive is the grating |

The cavity QED is a genuine phase-preserving substrate. It does not create
the phase. To excite only mode `d`, the drive must be
`exp(2*pi*i*m*d/N)`, which is the grating. The public even drive excites the
degenerate pair equally.

## 2. Optical delay line with a phase-conjugate mirror

### L1. The model

A Mach-Zehnder with a delay `Delta` and a phase-conjugate mirror (PCM). The
PCM maps `E -> E*`. The output intensity with a phase `phi` is

```text
I = |E + exp(i*phi) E*|^2.
```

For a real input `E = c`, `I = 2c^2 (1 + cos phi)`, independent of `d`. For a
complex input `E = c + i*s`, the cross term is
`2 Re(exp(i*phi) (E*)^2)`, which contains `4*c*s` at `phi = pi/2`.

### L2. The measured output

```text
N=15: mean I (real,0) 2.000000, (real,pi/2) 1.000000
      mean I (cplx,0) 2.000000, (cplx,pi/2) 2.000000
      d vs N-d max|I diff|: phi=0 6.5e-14, phi=pi/2 3.978
N=21: phi=0 4.6e-14, phi=pi/2 3.989
N=35: phi=0 8.5e-14, phi=pi/2 3.996
```

At `phi = 0` the output is even: the `d` and `N-d` patterns agree to
`1e-13`. At `phi = pi/2` the output is odd: the patterns differ by `~4`.

### L verdict

| Claim | Status | Evidence |
|---|---|---|
| The PCM conjugates the field | **Yes** | `E -> E*` |
| The PCM alone breaks the symmetry | **No** | `phi=0` even to `1e-13` |
| A `pi/2` phase reads the odd quadrature | **Yes**, but phase is the reference | diff `~4` |
| The PCM creates the odd quadrature | **No** | it conjugates what is there |

The PCM is a conjugation, not a source. The `pi/2` phase shift (or the PCM
pump phase) is the reference. A phase-conjugate mirror is a nonlinear optical
process pumped by a coherent beam; the pump phase is the section.

## 3. Spin ensemble / Hahn echo

### M1. The model

`N` spins with a frequency gradient `omega_k = 2*pi*k/N`, storing the
spin-wave coherence `M_k = exp(2*pi*i*k*d/N)`. The free-induction decay is
`S(t) = sum_k M_k exp(i*omega_k*t)`; the Hahn echo refocuses the gradient and
returns `S_echo = sum_k M_k`.

### M2. The measured echo

```text
N=15, d=1: |echo complex| 1.3e-15, |echo real| 6.7e-16, FID peak 1
N=21, d=1: |echo complex| 2.4e-15, |echo real| 0.0,     FID peak 1 (real peak 20)
N=35, d=3: |echo complex| 1.1e-14, |echo real| 3.8e-15, FID peak 3
```

The Hahn echo is zero for the phase ramp: it refocuses the gradient and
erases the mode. The gradient echo (the FID) peaks at `d` for the complex
state, and at both `d` and `N-d` for the real state (`N=21`, real peak `20`).

### M verdict

| Claim | Status | Evidence |
|---|---|---|
| The ensemble stores the coherence | **Yes** | spin-wave `M_k` |
| The Hahn echo reads the orientation | **No** | echo `~1e-15` |
| The gradient echo reads the mode | **Yes** | FID peak at `d` |
| The gradient/detector phase is a reference | **Yes** | needed to fix the sign |
| The ensemble creates the coherence | **No** | it stores it |

The spin ensemble is a memory, not a source. The Hahn echo refocuses the
gradient and erases the phase ramp; the gradient echo preserves it, but the
gradient and the detector phase are the reference.

## 4. The comparison

| Substrate | What it preserves | Readout cost | Creates the phase from even data? |
|---|---|---|---|
| K. Cavity QED | complex mode amplitude | `T2 ~ N^2/(4*pi^2 J)` worst case; one photon per mode | **No**: public drive excites `d` and `N-d` equally |
| L. PCM delay | conjugate quadrature | one phase setting; pump phase is the reference | **No**: `phi=0` is even |
| M. Spin ensemble | spin-wave coherence | `T2 > 1/Delta_omega`; gradient/detector phase | **No**: Hahn echo erases the ramp |

The best storage substrate is cavity QED: a single photon in the mode is
enough, and the phase is preserved for `T2`. But the public drive is even, so
it excites the degenerate pair equally. The preparation of a single traveling
wave requires the grating.

The PCM is the best *readout*: a `pi/2` phase shift reads the odd quadrature.
But the `pi/2` phase is the reference, and the PCM pump is a coherent beam.

The spin ensemble is the best *memory*: it stores the coherence for `T2`.
But the Hahn echo refocuses the gradient and returns zero for a phase ramp.

## 5. The bottleneck

All three substrates satisfy the "phase preservation" half of the
requirement. None satisfies the "phase creation" half. The missing object is
not a carrier; it is a **coherent drive that selects one of the degenerate
modes**. That drive is `exp(2*pi*i*m*d/N)`, which is the grating. The public
data is its real part, which is even.

This is the same data-processing statement in three physical languages:

- the cavity field built from the public drive has `Im/Re = 0`;
- the PCM output at `phi=0` is even to `1e-13`;
- the Hahn echo of the phase ramp is `~1e-15`.

The phase is not lost because the substrate is bad. It is absent from the
public drive.

## 6. What would change the verdict

- A coherent drive with the phase `2*pi*m*d/N` at `mu ~ N` and phase
  precision `1/N`. This is the grating, not the public data.
- A public process that creates the coherence from the even data. The
  data-processing inequality says this is impossible if the public state is
  identical for `d` and `N-d`.
- A physical substrate with a built-in odd reference that is not
  `d`-dependent. The PCM pump and the spin-echo pulse phase are such
  references, but they must be phase-locked to the signal; locking them to
  `d` is the smuggle.

## 7. Reproduction

```text
python3 exp_substrates.py
```

NumPy only. Results in `exp_substrates_results.json`.
