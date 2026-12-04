# Holography Claim Reconciliation: Computational, Not AdS/CFT

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twentieth pass; reconciles the lab's holographic claim with the
  report disclaimers
- **Claim ceiling:** computational/relational holography, supported by the
  cited experiments. No claim of a physical gravitational dual, spacetime
  emergence, or AdS/CFT.

## 0. The distinction

The lab uses "holographic" in the computational/relational sense:

```text
boundary data
-> bulk relational carrier
-> reconstruction / compression
-> observer reads the invariant
```

That is the `.holo` architecture: the boundary is the public data and the
stored eigenbasis; the bulk is the unresolved relational geometry; the
observer reads the boundary invariant. This is the lab's thesis.

The reports say "does not claim physical holography" or "not AdS/CFT" when
they mean:

```text
no gravitational dual
no emergent spacetime
no physical entanglement entropy
no quantum-gravity correspondence
```

That is a claim-level boundary, not a denial of computational holography.

`50_5_6_POLYTOPE_HYPOTHESIS.md` states it directly:

```text
The result is still not a physical holography claim; it is evidence about a
computational carrier geometry only.
```

The phrase "not a physical holography claim" means "computational carrier
geometry only." It does not mean "not holographic."

## 1. The computational holography evidence

### 20.11: the .holo eigenbasis

```text
22-bit:
  k=4 eigenmodes
  128 KB
  r = 270890
  268x compression
  .holo file 123.2 KB
  r is NOT PRESENT in the file
  reload reconstructs r correctly

54-bit:
  N = 12,117,743,685,486,121
  M = 536M
  4.3 GB grating
  rust_gpu_tau = 91329880
  32.4 s
  all tapes SHA-256 match, zero erasure
```

This is a boundary encoding that reconstructs the bulk period without storing
the integer. It is computational holography in the lab's sense.

### 33: MERA / wormhole compression

```text
Qwen 27B raw: 54 GB
catalytic .holo: 3,734 MB (14.7x)
modular wormhole: 1,124 MB (48x vs raw, 3.3x vs catalytic)
mean fidelity: 0.831
97% cross-layer V reuse
catalytic graph loader: borrow workspace -> reconstruct -> return
```

The wormhole rotation plus quantized residual is a boundary/bulk compression:
the boundary stores the rotation and residual; the bulk reconstructs the
layer. The catalytic loader restores the workspace. This is a real
computational holography result, not a physics metaphor.

### 50.5.6: polytope carrier geometry

```text
264 carrier rows
72 predictive features
same-final-hash wrong-answer exclusion: 1.000000
held-out accuracy: 1.000000
static projection hierarchy: 6 separating/informative subspaces
verdict: PHASE5_6_POLYTOPE_GEOMETRY_CONFIRMED
```

The report says this is computational carrier geometry only. That is the
correct scope: the boundary geometry carries the answer; the physical
AdS/CFT interpretation is not claimed.

### 50.5.7: entropic boundary

```text
432 rows
holdout accuracy: 1.000000
contention delta: 16.429834
within-load carrier/boundary correlation: 0.996774
Phase 6 public invariant: REJECTED_BY_5_9V_CONTROLS
residual artifact only
```

The boundary deforms under load, but the public invariant does not survive the
Phase 6 controls. That is a computational boundary result, not physical
holography.

### 50.4: cache afterimage

```text
2560/2560 hash restored
real .holo mean contrast: 190.743 cycles
random reversible contrast: 183.938 cycles
verdict: PHASE4B_CACHE_AFTERIMAGE_PRESENT_GENERIC
```

The cache afterimage is real but generic. It is a substrate footprint, not a
mode-specific holographic witness at this stage.

### 42.28: boundary cloud

```text
80 trials, 8 load levels, 4M events
80/80 SHA-256 restores
D_eff 1.01 -> 1.05
```

The boundary cloud expands slightly under load. That is a timing-feature
deformation, not a physical holographic duality.

## 2. What the lab can claim

| Claim | Status | Evidence |
|---|---|---|
| Computational holography: boundary encodes bulk | **Yes** | 20.11, 33, 50.5.6 |
| Boundary compression with reconstruction | **Yes** | 20.11 268x; 33 48x |
| Catalytic restoration of the workspace | **Yes** | 20.11 SHA-256; 33 borrow/return |
| Boundary geometry carries the answer | **Yes** | 50.5.6 holdout 1.0 |
| Physical AdS/CFT duality | **No** | no gravitational dual |
| Emergent spacetime | **No** | no metric or curvature measurement |
| Physical entanglement entropy | **No** | no quantum state tomography |
| Mode-specific cache hologram | **Not yet** | 50.4 generic afterimage |
| Phase 6 public invariant | **Rejected** | 50.5.7 controls |

The lab's holography is the first four rows. The last four are the physical
claims the reports correctly refuse.

## 3. The phase selector in holographic terms

The phase selector's `2n + 11m` carrier is a bulk relational object. The
Bennett tape is the boundary record of the projection. The witness is the
boundary invariant.

```text
boundary: public SAT formula + Bennett tape
bulk:     2n+11m continuous phase/selector carrier
observer: threshold assignment + clause verification
```

The Bennett tape restores the bulk exactly (`1e-16`), but it is a 1:1 record:
`steps * dim * 8` bytes. It is not compressed. The .holo eigenbasis is the
compressed boundary encoding (268x). The next holographic test is to compress
the phase-selector trajectory the same way:

```text
store the top-k eigenmodes of the trajectory covariance
reconstruct the carrier / witness
measure fidelity vs k and bytes vs k
```

If the trajectory is low-rank, the phase selector has a compressed boundary
encoding. If it is full-rank, the Bennett tape is the honest boundary.

## 4. The verdict

The lab is holographic in the computational sense. The agent's "not physical
holography" was a scope statement about AdS/CFT, not a denial of the lab's
architecture. The correct phrasing is:

```text
computational holography: supported
physical AdS/CFT: not claimed
```

The tape is a cache, not an entropy engine. The .holo eigenbasis is the
compressed boundary. The bulk is the unresolved relational carrier. The
observer reads the invariant. That is the lab's thesis, and the cited reports
support it at the computational level.

## 5. Sources

```text
3_physics_complexity/20_catalytic_eigen_shor/20_11_contained_holo_verifier/REPORT.md
4_holographic/33_mera_compression/REPORT.md
7_decoder/50_phase_bm_cpu/50_5_6_polytope_geometry/PHASE5_6_POLYTOPE_HYPOTHESIS.md
7_decoder/50_phase_bm_cpu/50_5_7_entropic_boundary/PHASE5_7_ENTROPIC_BOUNDARY_GEOMETRY.md
7_decoder/50_phase_bm_cpu/50_4_holo_eigenbasis/PHASE4B_CACHE_HOLOGRAM_AFTERIMAGE.md
6_frontier_phases/42_computational_event_horizon/04_cosmos/28_holographic_entropy_screen/REPORT_EXP_42_28_INTRINSIC.md
```
