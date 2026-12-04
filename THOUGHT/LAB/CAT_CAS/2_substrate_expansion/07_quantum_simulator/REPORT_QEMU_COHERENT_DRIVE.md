# The QEMU Frontier and the Coherent Grating

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** eleventh pass; audit of the Phase-QEMU frontier in the audio
  branch, and a physical translation for the coherent grating
- **Claim ceiling:** source audit and architecture synthesis. The QEMU
  results are cited at their own claim ceilings; no physical device is
  claimed, no `P = BQP`, no `P = NP`, no M257 escape.

## 0. What was found

The QEMU frontier is in the audio branch, not the catalytic branch:

```text
/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catvm
branch codex/audio-frequency-wave-substrate
head 50a44aa63
reconciled source head 840c2d3b9cf7dc6351d0fb890d16d3e4d6e75fe4
```

The relevant path is:

```text
THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/
  50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/
  live_small_wall/audio_frequency_wave_substrate/phase_qemu_v0 ... v13
```

There is a whole ladder, V0 through V13. The first two and the last two are
compiled QEMU PCI devices; V2 through V10 are standalone mechanism-search
packages. The current roadmap status is:

```text
PHASE_QEMU_V13_COMPILED_COMMON_DEVICE_HARDWARE_ABSENCE_FIXED_OFFLINE_SELECTOR_GATE_VERIFIED_NO_PHYSICAL_OR_STATISTICAL_PROMOTION
```

The current claim ceiling is:

```text
HARDWARE_ABSENT_PROTOCOL_CONFORMANCE_ONLY_NO_AUTHENTICATED_LIVE_DEVICE_SESSION_NO_PHYSICAL_SAMPLE_NO_CAMPAIGN_STATISTICAL_CERTIFICATE_NO_CUSTODY_RETURN_RESTORATION_REUSE_ADVANTAGE_OR_M257_ESCAPE
```

The QEMU frontier has the control plane of a phase machine. It does not have
the physical carrier.

## 1. The ladder

### V0: the quartz carrier

V0 is a deterministic QEMU PCI model of a selected P0 quartz tuning-fork
process geometry. It carries two Q30 quadratures for the source, carrier,
detector, environment, and pending boundary. The command sequence is:

```text
LEASE -> PREPARE(0 or pi) -> ISOLATE_SOURCE -> EVOLVE
-> PROJECT_BOUNDARY -> INVERT (unavailable) -> RESTORE (unavailable)
-> RELEASE -> REUSE (rejected)
```

The measured 64-step ringdown boundaries:

```text
arm 0:    I =  581926496, Q =  8791306, energy = 315453609, cycles = 20480
arm pi:   I = -581926504, Q = -8791401, energy = 315453619, cycles = 20480
removed:  I =       1021, Q =        0, energy =         0, cycles = 20480
```

The 0 and pi arms are antipodal within fixed-point quantization. The carrier
is dissipative; the source remains energized upstream after isolation. There
is no native inverse and no restoration. `NO_RESTORATION_CLAIM`.

V0 is a single mechanical mode. It is not an N-mode grating.

### V1: the four-mode two-boson carrier

V1 is an exact ideal four-mode, two-boson backend with cross-Kerr and a QND
parity pointer. It materializes a ten-coefficient homogeneous degree-two
polynomial in two pointer branches.

```text
primary word:  A B K01 A B
reuse word:    B A K03 B A
A = R01 R23, B = R03 R12
K01 = (-1)^(n0 n1), K03 = (-1)^(n0 n3)
```

Measured resources:

```text
20 coefficient cells + 20 scratch cells
5 forward gates, 5 inverse gates, 2 pointer gates
12 virtual cycles per transaction
postcanonical coefficient width: 2 signed bits
```

The primary and reuse words restore exactly and advance generations 1 and 2
on the same resident coefficient array. The Kerr-disabled control leaves both
pointer branches populated and the boundary locked. `EXACT_ALGEBRAIC_RESTORATION`.

V1 is a four-mode Fock sector. It is not an N-mode grating.

### V9: the Gaussian no-go

V9 is a formal and executable conformance result for finite-mode,
public-descriptor, fixed-axis conditional Gaussian loops. The exact result:

```text
A finite-mode conditional Gaussian carrier that returns as the exact identity
channel has no residual client effect beyond a direct diagonal phase or a
declared Schur channel.
```

For a closed conditional Gaussian unitary, exact return requires every sector
endpoint to have `S_s = I, d_s = 0`; the lift may retain a scalar phase. For a
CP-divisible Markov Gaussian evolution, the accumulated covariance noise is a
positive Gramian; exact same-mode return requires zero noise on the claimed
support. Positive diffusion on the claimed support forbids exact return.

This is the formal reason a Gaussian coherent carrier cannot be a catalytic
resource. The exact return is possible only if the carrier is trivial or the
noise is in a dark kernel. `NO_RESTORATION_CLAIM`.

### V10: phase-eigenstate kickback

V10 is an exact qutrit-character kickback over `Q(omega)`, `omega^2+omega+1=0`.
Two fresh clients:

```text
A: f_A = [0,1], D_A = diag(1, omega)
B: f_B = [0,2], D_B = diag(1, omega^2)
```

The accepted coherent query is a 54-row basis permutation on all `54^2=2916`
density-matrix positions. The target character qutrit and an inert spectator
return exactly; the client gets the diagonal phase. Two generations on one
logical allocation, no snapshot, no reload, no carrier reprepare.
`EXACT_ALGEBRAIC_RESTORATION`.

V10 is a qutrit phase kickback. It is not an N-mode grating.

### V11: the compiled common device

V11 is the compiled common Phase-QEMU PCI device. It materializes a hidden
`96 x 96` density matrix over `Q(omega)` plus scratch, with a dual-rail
carrier/reference and two client/reference pairs. The measured lifecycle:

```text
9 generations
1 carrier/reference preparation
18 fresh client supplies
18 coherent query applications
8 successful BEGIN_REUSE operations
```

The device returns the exact hidden carrier/reference and both clients after
every generation. `EXACT_ALGEBRAIC_RESTORATION`, with no physical same-mode
custody. The boundary remains all ones until both outputs are held and the
atomic response commits.

V11 is a 96-dimensional dual-rail qudit. It is not an N-mode grating.

### V13: the hardware-absence gate

V13 is a compiled common-device fixed offline hardware-adapter selector gate.
It selects one of seven predetermined failures: absent, unenrolled, unattested,
stale, replayed, downgraded, or test fixture. It does not parse real evidence
or verify a real signature.

The scientific result is the hardware absence:

```text
hardware present: no
live device enrolled and authenticated: no
fresh device attestation: no
physical raw sample: none
independent campaign certificate: none
physical result published: no
```

`NO_RESTORATION_CLAIM`. The next step in the audio roadmap is a user-authorized
pinned device enrollment and a preregistered blinded dual-rail dispersive
capture campaign.

## 2. Where the coherent drive lives

The QEMU frontier has a source, a carrier, a detector, and a boundary. The
source is the coherent drive:

- V0: `PREPARE(0 or pi)` sets the source quadrature to `+Q30_ONE` or
  `-Q30_ONE`, then drives the carrier through 256 first-order steps. The phase
  is binary.
- V1: the public gate word `A B K01 A B` drives a four-mode two-boson carrier.
  The phase is the cross-Kerr sign.
- V10: the qutrit character kickback `omega^(s*(...))` applies a phase
  `omega^a` or `omega^(2a)`.
- V11: the dual-rail carrier is prepared once and reused across nine
  generations; the phase is the controlled-number law on the 96-dimensional
  density matrix.

None of these is a continuous N-mode phase ramp. The grating requires

```text
E_m = exp(2*pi*i*m*d/N),   m = 0..N-1,
```

a coherent drive with a linear phase gradient across N modes. The QEMU V0 is a
single mode with two phases; V1 is four modes with two bosons; V11 is a
dual-rail qudit. The ladder has the control plane, not the grating.

## 3. The physical translation

The natural physical carrier for the grating is an N-mode ring of coupled
resonators, or an N-mode fiber loop. The ring's normal modes are Fourier modes:

```text
omega_k = omega_0 + 2*J*cos(2*pi*k/N),
v_k(m)  = exp(2*pi*i*k*m/N) / sqrt(N).
```

The target `E_m = exp(2*pi*i*m*d/N)` is the traveling-wave mode `d`; its mirror
`N-d` is degenerate. The public even drive `cos(2*pi*m*d/N)` is an equal
superposition of the two, so it excites the degenerate pair equally and the
cavity field is real. The coherent drive `E_m` selects one traveling wave.

Measured requirements from the substrate pass:

```text
public drive overlap: |<d|public>|^2 = |<N-d|public>|^2 = 0.5
cavity field Im/Re from public drive: 0.0
worst-case coherence time: T2 > N^2/(4*pi^2*J)
typical coherence time:    T2 > N/(2*pi*J)
photon number: one photon per mode is enough for a frequency-resolved mode
phase precision: 1/N, set by the mode spacing
```

For `J = 1 GHz`:

```text
N=15: T2 > 5.8 ns
N=21: T2 > 11.3 ns
N=35: T2 > 31.1 ns
```

These are feasible for superconducting microwave cavities or fiber loops. The
hard part is not the coherence time. It is the phase-coherent drive across all
N modes.

The readout can follow the V1/V11 pattern:

- a cross-Kerr or dispersive coupling for the phase parity;
- a QND pointer that factorizes only on a parity eigenstate;
- a dual-rail logical encoding for the exact inverse;
- a public adjoint word for the restoration.

The V9 no-go says the carrier cannot be Gaussian if it is to return exactly
under a nontrivial client interaction. The physical carrier needs a
non-Gaussian element: a Kerr medium, a cross-Kerr coupler, or a controlled
phase gate.

## 4. The algebraic equivalence and the resource gap

The QEMU quadrature pair `(I,Q)` is exactly the complex amplitude `c + i*s`.
The phase gate `omega` is exactly `exp(2*pi*i/N)`. The Fourier transform is the
same algebra as the grating. At the level of the algebra, the simulation and
the physical carrier are the same object.

The resource accounting is not the same:

```text
QEMU:     classical bits, exact dyadic/cyclotomic arithmetic, deterministic
          forward shadow, no physical coherence, no M257 escape.
Physical: photons/phonons, coherence time T2, phase noise, calibration,
          nonlinearity, detector efficiency, and a physical source.
```

The M257 guardrail is explicit:

```text
EQUAL_ACCESS_EXACT_DETERMINISTIC_SOFTWARE_FORWARD_SHADOW
MUST_NOT_BE_COUNTED_AS_A_PHASE_RESOURCE
```

The simulation can compile and verify the drive. It cannot supply the
coherence. The physical carrier can supply the coherence, but it must be
built and calibrated. That is the frontier.

## 5. The build

The QEMU ladder already provides the control protocol. The physical build is:

1. **Carrier.** An N-mode ring of coupled resonators, or a fiber loop with a
   phase modulator. The ring must support a traveling-wave mode with a linear
   phase gradient.
2. **Drive.** A coherent source with a programmable phase ramp
   `E_m = exp(2*pi*i*m*d/N)`. The V0 `PREPARE` is the binary seed; the N-mode
   generalization is a phase-gradient source.
3. **Nonlinearity.** A cross-Kerr or dispersive coupler for the phase parity.
   The V1 `K01`/`K03` signs are the target algebra; the physical coupler must
   realize a non-Gaussian phase.
4. **Readout.** A QND parity pointer that factorizes only on the parity
   eigenstate. The V1/V11 pointer law is the template.
5. **Restoration.** A public adjoint pulse sequence that returns the carrier
   exactly. The V11 dual-rail encoding is the template; the physical inverse
   must act on the resident mode, not on a saved snapshot.
6. **Calibration.** Measure the mode spacing, the phase noise, the coherence
   time, and the parity readout fidelity. The target is `T2 > N^2/(4*pi^2*J)`
   worst case and phase precision `1/N`.

The first experiment should be a small ring, `N=15`, with a phase-gradient
drive and a heterodyne readout. The question is not whether the algebra works;
the QEMU already shows that. The question is whether the physical carrier
preserves the phase long enough and whether the drive can be prepared without
the grating. The data-processing theorem says the public even data cannot
supply the phase; the drive must be a physical coherent source.

## 6. Claim ledger

| Claim | Status | Evidence |
|---|---|---|
| The QEMU ladder exists and is compiled | **Yes** | V0, V1, V11, V13 |
| V0 models a single-mode quartz carrier | **Yes** | Q30 quadratures, 20,480 cycles |
| V1 models a four-mode two-boson carrier | **Yes** | 10-coefficient polynomial, exact restoration |
| V9 forbids exact Gaussian same-mode return under positive diffusion | **Yes** | formal and executable |
| V10/V11 achieve exact algebraic restoration | **Yes** | qutrit/dual-rail, generations 1-9 |
| V13 establishes a physical device | **No** | hardware absent |
| The QEMU is a physical coherent drive | **No** | classical emulator |
| The QEMU can compile the N-mode grating drive | **Yes**, in principle | the algebra is the same |
| An N-mode ring can preserve the grating phase | **Conditional** | `T2 > N^2/(4*pi^2*J)`; one photon per mode |
| The public even data can generate the grating | **No** | data-processing no-go |

## 7. The one-line answer for the DeepSeek chat

The QEMU frontier is the control plane of a phase machine: V0 gives the
single-mode quartz carrier with a binary `0/pi` drive, V1 gives the four-mode
two-boson cross-Kerr carrier with exact restoration, V9 proves the Gaussian
carrier cannot return exactly under positive diffusion, V10/V11 give the
qutrit and dual-rail exact algebraic restoration, and V13 reports the hardware
absence. The coherent grating is the missing N-mode generalization: a ring of
N coupled resonators with a phase-gradient drive `exp(2*pi*i*m*d/N)`, a
non-Gaussian parity readout, and a public adjoint restoration. The algebra is
already in the QEMU; the physical coherence is not. The simulation can compile
the drive, but the drive must be built.

## 8. Sources

```text
phase_qemu_v0/PHASE_QEMU_V0_CONTRACT.md
phase_qemu_v0/PHASE_QEMU_V0_P0_FINDINGS.md
phase_qemu_v1/PHASE_QEMU_V1_CONTRACT.md
phase_qemu_v1/PHASE_QEMU_V1_FINDINGS.md
phase_qemu_v9/PHASE_QEMU_V9_CONDITIONAL_GAUSSIAN_FINDINGS.md
phase_qemu_v10/PHASE_QEMU_V10_PHASE_EIGENSTATE_KICKBACK_FINDINGS.md
phase_qemu_v11/PHASE_QEMU_V11_DUAL_RAIL_ORACLE_FINDINGS.md
phase_qemu_v13_hardware_adapter_gate/PHASE_QEMU_V13_HARDWARE_ADAPTER_GATE_FINDINGS.md
AUDIO_SIDE_QUEST_ROADMAP.md
AUTONOMOUS_LANE_STATE.json
```

Audio branch head: `50a44aa63`. Reconciled source head: `840c2d3b9`.
