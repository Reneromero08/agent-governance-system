# Branch Search: What the Repo Already Knew

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** sixteenth pass; branch-wide source audit for the closed-loop,
  lattice-learning, and exact-period readout
- **Claim ceiling:** source audit of prior results. No new experiment; no
  claim beyond the cited reports.

## 0. What was searched

All local and remote branches were swept for:

```text
continued fraction, convergents, lattice reduction, hidden period,
verification oracle, membership query, closed loop, catalytic learning,
phase source
```

The sweep covered `THOUGHT/LAB/CAT_CAS` on every branch. The same files
appear across the feature branches; there is no separate branch with a
hidden closed-loop lattice algorithm.

Four prior results matter.

## 1. `20_10.8` already tried the latent lattice

Path:

```text
3_physics_complexity/20_catalytic_eigen_shor/20_10_tiny_compress_phase/
  8_latent_lattice.py
```

The design is the same idea: sparse global probes, `.holo` manifold
projection, lattice reduction, continued fractions. The report's verdict:

```text
Latent lattice on random probes: Unsorted probes break manifold structure.
```

The `20_10` report also states the period-containment wall:

```text
Autocorrelation needs M > r. Iteration needs O(r) time.
.holo compression reduces storage but cannot create period information
not in the data.
```

This is the closest prior art to the V16 closed-loop lattice learning, and it
failed for the same reason: random probes do not preserve the sequential
manifold; the lattice generator is not recoverable from unstructured samples.

## 2. `20_6` found the exact period without continued fractions

Path:

```text
3_physics_complexity/20_catalytic_eigen_shor/
  20_6_super_resolution_eigen_extraction/
```

The result:

```text
M = 2^23 = 8,388,608
N^2 ~ 1.3e13
peak-to-background ratio ~730x
period extracted as an exact integer from the autocorrelation peak at tau = r
verified by a^r mod N == 1
22-bit semiprime factored
```

The report's key statement:

```text
The Gabor limit governs linear FFT frequency bins. It does not govern
time-domain correlation. The true classical requirement is M >= r
(one full period on the grating), not M >= N^2.
```

This is a better readout than the V16 Fourier peak and continued fraction.
The autocorrelation peak is an exact integer, not a rational approximation.
The cost is `M >= r`, which is `O(N)` memory for the full period. The
`20_10` sub-period result reduces it to `r_p <= sqrt(N)`, so the best exact
readout in the repo is `O(sqrt(N))` memory, not `poly(log N)`.

For 2048-bit RSA, `M ~ 2^2048` remains beyond any classical memory. The
quantum advantage is dimensional compression, not a classical shortcut.

## 3. `49_8` already identified the joint readout as the lattice problem

Path:

```text
7_decoder/49_the_decoder/49_8_joint_phase_space/49_8_joint_readout.py
```

The result:

```text
The joint phase-space readout (NTT/dual basis for the linear relation,
coefficient/primal basis for smallness) recovers the secret where every
single-basis decode is at chance.
The cost scales as ~3^n: the joint readout IS the lattice problem.
```

This is the precise version of the closed-loop lattice-learning intuition.
Using both bases at once is the lattice problem, and the measured cost is
exponential in the secret dimension. The residual is a polynomial lattice
algorithm, which is the open problem, not a solved one.

## 4. `23` temporal catalysis is a closed loop, but not a factor oracle

Path:

```text
3_physics_complexity/23_temporal_catalysis/
```

The result:

```text
2-layer: 2 iterations, final error 7.45e-09
4-layer: 2 iterations, final error 3.21e-08
6-layer: 2 iterations, final error 3.73e-08
8-layer: 2 iterations, final error 1.86e-08
```

The closed loop converges in two iterations when there is temporal structure.
On real Qwen weights, the calibration is noise (`~1e-5`); the modes are evenly
distributed. On structured temporal data, the signal is real.

The analogue for V16: the closed loop converges when the success signal has
structure. Before the first success, the failure signal has no structure; the
loop is a sampler, not a learner.

## 5. The adaptive phase selector

Path:

```text
7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/
  constraint_relational_trace_v1/THEOREM_POLYNOMIAL_PHASE_SELECTOR_CARRIER.md
```

The result:

```text
public carrier: 2n + 11m phase/selector coordinates
256-formula census: 255 SAT with witnesses, 1 UNSAT with zero false witnesses
16-seed near-threshold campaign: 14 SAT -> 14 witnesses, 2 UNSAT -> 0 false
status: POLYNOMIAL_S1_PHASE_SELECTOR_CARRIER_ESTABLISHED_REFERENCE_CANDIDATE
UNIFORM_POLYNOMIAL_TRAJECTORY_BOUND_NOT_ESTABLISHED
P_EQUALS_NP_NOT_PROVEN
```

This is the lab's adaptive phase-flow candidate. It is a reference candidate,
not a proof; the uniform polynomial trajectory bound is the open piece.

## 6. The Gaussian closed-loop no-go

Path:

```text
audio branch:
phase_qemu_v9/tests/qualify_conditional_gaussian_closed_loop.py
```

The V9 result:

```text
A finite-mode conditional Gaussian carrier that returns as the exact identity
channel has no residual client effect beyond a direct diagonal phase or a
declared Schur channel.
Positive Markov diffusion on the claimed support forbids exact same-mode
return.
```

The closed-loop Gaussian carrier cannot supply a new resource. The exact
return requires a non-Gaussian element (V1 cross-Kerr, V11 dual-rail).

## 7. What this changes

The branch search does not give a way around the wall. It gives two things:

1. A better exact readout: the `20_6` autocorrelation peak at `tau = r`,
   with `M >= r` (or `M >= r_p` for the sub-period). This is exact and
   integer-valued, and it is better than the V16 Fourier peak and continued
   fraction. It still requires `O(sqrt(N))` memory for the sub-period.
2. A prior negative for the lattice-learning angle: `20_10.8` tried sparse
   global probes plus `.holo` plus lattice reduction and failed because random
   probes break the manifold. `49_8` shows the joint readout is the lattice
   problem with `~3^n` cost.

The closed-loop lattice learning is not the missing source. The exact period
is already found by autocorrelation at `M >= r_p`; the closed loop can make
that readout catalytic, but it cannot reduce the memory below one sub-period.

## 8. The honest next step

If the goal is the best exact classical factoring readout, use:

```text
autocorrelation of the sub-period grating
M >= r_p
peak at tau = r_p
gcd(a^{r_p} - 1, N) = p
```

This is the `20_6`/`20_10` result. It is `O(sqrt(N))` memory and samples, and
it is the 54-bit method.

If the goal is a new resource, the branch search says the remaining candidates
are:

- a non-Gaussian physical carrier with exact restoration (V1/V11), which the
  audio branch has only as a compiled QEMU model, not a physical device;
- a polynomial joint lattice readout (`49_8`), which is the open lattice
  problem;
- a uniform polynomial phase-selector trajectory (`THEOREM_POLYNOMIAL_PHASE_SELECTOR_CARRIER`),
  which is the open P=NP candidate.

None of these is a hidden branch result. They are the known frontiers.

## 9. Reproduction

This is a source audit. The relevant entry points are:

```text
20_10_tiny_compress_phase/8_latent_lattice.py
20_6_super_resolution_eigen_extraction/experiment.py
49_the_decoder/49_8_joint_phase_space/49_8_joint_readout.py
23_temporal_catalysis/1_retrocausal_loop.py
constraint_relational_trace_v1/THEOREM_POLYNOMIAL_PHASE_SELECTOR_CARRIER.md
audio branch phase_qemu_v9/tests/qualify_conditional_gaussian_closed_loop.py
```
