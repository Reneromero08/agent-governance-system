# The Section Generator: Conditional on Coherence

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** ninth pass; tests the simplest public section generator, a
  delay-line self-homodyne
- **Claim ceiling:** measured interference phases and phase-estimation costs.
  No claim that a physical coherent substrate exists; no `P = BQP`, no
  `P = NP`.

## 0. What was asked

The previous pass showed the public bundle is trivial: the gauge-invariant
trace, the Kerr output, and the entanglement spectrum are even. The remaining
question is whether a public process can *produce* a section correlated with
`d`, rather than read one.

The simplest candidate is a delay-line self-homodyne. It splits the signal,
delays one arm by `Delta` steps, and measures the phase of the interference
term

```text
E_k^* E_{k+Delta}.
```

The delay `Delta` is a public choice, not a `d`-dependent reference. The
question is whether the interference phase carries the orientation.

## 1. The three states

For a coherent state `E_k = exp(2*pi*i*k*d/N)`, the interference term is

```text
E_k^* E_{k+Delta} = exp(-2*pi*i*Delta*d/N),
```

independent of `k`. The phase is `-2*pi*Delta*d/N` in this convention, and it
flips sign for `N-d`.

For the real public state `E_k = cos(2*pi*k*d/N)`, the interference term is
real:

```text
E_k E_{k+Delta} = cos(2*pi*k*d/N) cos(2*pi*(k+Delta)*d/N).
```

Its mean is `(1/2) cos(2*pi*Delta*d/N)`, which is the same for `d` and `N-d`.
The phase is `0` or `pi`, not a continuous function of `d`.

For a diagonal mixture, the interference term averages to zero. There is no
phase to measure.

## 2. The measured phases

```text
N=15, d=1, Delta=1:
  pure state: phase(d) = -0.418879, phase(N-d) = +0.418879, sum = -1.7e-16
  real state: phase(d) = +0.000000, phase(N-d) = +0.000000, diff = 0.0

N=21, d=1, Delta=1:
  pure state: phase(d) = -0.299199, phase(N-d) = +0.299199, sum = +1.1e-16
  real state: phase(d) = +0.000000, phase(N-d) = +0.000000, diff = 0.0

N=35, d=3, Delta=1:
  pure state: phase(d) = -0.538559, phase(N-d) = +0.538559, sum = +1.1e-16
  real state: phase(d) = +0.000000, phase(N-d) = +0.000000, diff = 0.0
```

The pure coherent state's phase is antisymmetric under `d -> N-d`; the real
public state's phase is even and carries no orientation.

## 3. The phase-precision cost

To resolve `d` among `N` phases, the homodyne needs phase precision
`sigma ~ 1/N`. With `mu` photons, the shot-noise phase error is
`sigma = 1/sqrt(mu)`, so the cost is `mu ~ N^2`. The probability of a correct
estimate is

```text
P(correct) = erf( (pi/N) / (sigma*sqrt(2)) ).
```

Measured:

```text
N=15:
  mu=N      (0.067 N^2): P = 0.58272
  mu=N^2/4  (0.249 N^2): P = 0.88296
  mu=N^2    (1.000 N^2): P = 0.99832
  mu=4N^2   (4.000 N^2): P = 1.00000

N=21:
  mu=N      (0.048 N^2): P = 0.50700
  mu=N^2/4  (0.249 N^2): P = 0.88336
  mu=N^2    (1.000 N^2): P = 0.99832

N=35:
  mu=N      (0.029 N^2): P = 0.40460
  mu=N^2/4  (0.250 N^2): P = 0.88362
  mu=N^2    (1.000 N^2): P = 0.99832
```

At `mu = N` (one photon per mode) the success probability falls toward chance
as `N` grows. At `mu = N^2` it is `0.99832` for all three sizes. The `N^2`
scaling is the phase-precision price.

## 4. Verdict

| Claim | Status | Evidence |
|---|---|---|
| A delay-line self-homodyne can read the orientation | **Yes, for a coherent state** | phase `+/-0.418879` flips |
| It works on the real public state | **No** | phase `0.000000` for both |
| It works on a diagonal mixture | **No** | no interference |
| The delay is a public section | **Yes** | `Delta=1` is a public choice |
| The section is free | **No** | `mu ~ N^2` photons |
| The current `.holo` data is coherent | **No** | the public quadrature is even |

The section generator exists, but it is conditional on coherence. It does not
create the odd quadrature; it reads it. The delay is a public section, but the
signal must already have the phase. The current `.holo` public data does not:
the 50.6 measurement finds the conjugate quadrature zero to machine precision.

## 5. The two options, now precise

The user's two-option conclusion is the right frame:

1. **The `.holo` is a compressed cache.** The 54-bit run is a classical
   `O(sqrt(N) log N)` method with a heuristic hit rate. The bundle is trivial;
   the public data is the base; the orientation is a section that the cache
   does not store. This is a useful engineering result, not a paradigm shift.
2. **The paradigm shift requires a coherent physical substrate.** The
   self-homodyne shows the precise resource: a phase-coherent state with
   `N^2` photons (or an equivalent phase reference). The current `.holo`
   substrate is not coherent; a substrate that preserves the quadrature would
   be the physical odd observable. Whether such a substrate exists is an
   experimental question, not a mathematical one.

The self-homodyne does not decide between the options. It makes option 2
concrete: the missing resource is coherence plus phase precision, not a
mathematical section. A public delay is not enough; the state must have the
phase.

## 6. What would change the verdict

- A physical substrate that preserves `E_k = exp(2*pi*i*k*d/N)` (or an
  equivalent coherent quadrature) at `mu ~ N` with phase precision `1/N`.
  The self-homodyne would then recover `d` in `O(N)` photons, not `N^2`.
- A public process that creates the coherence from the even public data. The
  data-processing inequality says this is impossible if the public state is
  exactly the same for `d` and `N-d`; the process must break the symmetry.
- A phase reference that is public and not `d`-dependent. The delay line is
  such a reference, but it only works if the signal is coherent.

## 7. Reproduction

```text
python3 exp_j_selfhomodyne.py
```

NumPy only. Results in `exp_j_selfhomodyne_results.json`.
