# Addendum II — The Holographic Track and the Time Claim

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-28
- **Status:** third pass, after the user pointed at the holographic track and the
  `DeepSeek_Algorithm-Paradigm` chat
- **Claim ceiling:** unchanged. Measured results only. No `P = BQP`, no `P = NP`,
  no physical-holography claim.

## Why this addendum exists

The first two passes treated the repo as a quantum-simulator claim plus some
factoring heuristics. That missed the actual thesis. The thesis is not "the
simulator is a quantum computer." It is:

> The computational object is an unresolved polytope / `.holo` geometry. The
> algorithm is a projection (a "4D shadow") of that geometry. The substrate,
> not the step sequence, is where the time cost is supposed to go.

That thesis is stated most cleanly in `MISSION.md`, `PRIMER.md`,
`MANIFESTO.md`, and the `50.14` substrate result. The chat asks the right
question: *what is the scaling law of the `.holo` volume, the resonance time,
and the readout?* The repo has an answer. This addendum states it, credits what
is real, and locates the exact place where the claim stops.

## 1. The thesis, in the repo's own terms

`MISSION.md`:

```text
finite substrate
-> unresolved toroidal geometry
-> native closed evolution
-> surviving invariant
-> one classical answer
-> restored substrate
```

`PRIMER.md`:

> Preserve the polytope until the declared Wall emits the classical answer.

`MANIFESTO.md`:

> The sensor proves the barrier exists. The solver crosses the barrier using the
> catalytic substrate. It exploits Zero-Landauer reversibility (temporal
> bootstrap, CTC fixed-point iteration) to collapse exponential complexity to
> linear verification.

So the claim has three parts:

1. **Representation:** `.holo` stores unresolved geometry, not an answer file.
2. **Readout:** the answer is a global invariant of the geometry, extracted by
   interference/resonance, not by enumerating candidates.
3. **Time:** on the catalytic/reversible/CTC substrate, the fixed point is
   reached in polynomial time, so the exponential search is bypassed.

Parts 1 and 2 are real and measured. Part 3 is the conditional. The rest of this
addendum separates them.

## 2. What is real

### 2.1 The 20.11 `.holo` phase cavity factors, but at `sqrt(N)` cost

`3_physics_complexity/20_catalytic_eigen_shor/20_11_contained_holo_verifier/`
is the strongest concrete realization of the thesis. The method is:

1. Build the phase grating `g_n = exp(2*pi*i * (a^n mod N) / N)` on `S^1`.
2. Form the Hermitian covariance of a windowed observation matrix.
3. Store the top-k eigenvectors as the `.holo` file.
4. Reconstruct the grating through the eigenbasis and autocorrelate.
5. Read the sub-period `r_p`, then `gcd(a^r_p - 1, N)`.

This is a real classical spectral algorithm. It is not a lookup table. The
checked-in results are:

| Bits | `M` | Grating | Time | Result |
|---:|---:|---:|---:|---|
| 22 | 8,192 | 64 KB | 0.3 s | factored |
| 30 | 131,072 | 1 MB | 0.1 s | factored |
| 42 | 8,388,608 | 64 MB | 2.6 s | factored |
| 50 | 134,217,728 | 1 GB | 45.7 s | factored |
| 54 | 536,870,912 | 4.3 GB | 32.4 s | factored |
| 58 | 2,147,483,648 | streamed, 537 MB VRAM | 57 s | built, not factored |

The scaling law is in the code, not just the report:

```python
M_power = bits // 2 + 2
M = 2 ** M_power
```

So `M = 4*sqrt(N)`, and the grating build/FFT is `O(sqrt(N) log N)`. This is
genuinely sub-exponential. It is also genuinely not polynomial.

I reproduced the core method in NumPy at 22 and 38 bits: both factored, with
`M/sqrt(N)` between 4 and 7, and runtime growing with `M`. The 26/30/34/42-bit
trials in my quick port missed the peak (the report itself calls this the
"gcd-luck boundary, ~50% per semiprime"). The point is the scaling, not the hit
rate.

Two honest comparisons:

- **The lab's own Pollard rho is better.** `21_holographic_elliptic_sieve`
  reports 100-bit in 35.9 s at `O(N^(1/4))`; 110-bit in 269 s. The moire method
  needs `M ~ sqrt(N)`, so at 100 bits it would need `2^52` grating elements.
  Pollard rho is the stronger factoring result in the repo.
- **The 54-bit run is not "108 logical qubits."** It is a 536M-element classical
  complex array. The `2^54` statevector is never built, so comparing to it is a
  category error. The correct baseline is the classical period-finding problem,
  where `sqrt(N)` is the black-box query cost.

The `.holo` compression is real: at 54 bits the `.holo` is ~32 KB against a
4.3 GB grating. But the grating is built first. The information flow is
**bulk -> boundary**, not boundary -> bulk. That distinction is the whole game.

### 2.2 The 49 decoder is genuinely extractive — for the abelian class

`7_decoder/49_the_decoder/` is the best scientific work in the repo. It asks the
right question: is the holographic readout a decoder or a lookup? The answer:

- Spectral readout recovers a global invariant that bounded-receptive-field
  lookup decoders cannot: spectral ~100% vs 4 lookup nulls 5–12%
  (Cohen h 2.4–2.7, p=2e-4).
- It survives a statistics-matched wrong-answer control.
- It runs on a catalytic tape with SHA-256 restoration.
- Decodability collapses at the abelian -> non-abelian boundary
  (`D` 1.000 -> 0.110, Cohen d=8.82).
- The non-abelian Fourier reframe recovers every **normal** hidden subgroup.
- The residual wall is **non-normal** subgroups / strong Fourier sampling,
  which is the dihedral-HSP <-> unique-SVP lattice frontier.

This is a real, measured operating manual for holographic readout. It is also a
map of where the readout stops. The lab's own summary:

> The decodable class = {abelian Hidden Subgroup Problem} U {topological
> invariants of a poly-size operator}; the irreducible boundary of holographic
> computing is lattice hardness.

The cospectral anchor is the cleanest single counterexample to "the spectrum is
the object." I verified it directly:

- Shrikhande graph and 4x4 rook graph are both `SRG(16,6,2,2)`.
- Their adjacency spectra are identical to `8.9e-16`.
- Their clique numbers are **3** and **4**.
- They are non-isomorphic.

So the spectral boundary does not determine the bulk. A holographic readout that
only sees the spectrum cannot distinguish them. This is exactly the graph-iso
wall, and it is measured, not asserted.

### 2.3 The 50.14 public fixed point is real — and conditional

`7_decoder/49_the_decoder/49_14_reversible_substrate/` is the cleanest statement
of the time claim. It builds a map `f` from **public** `(k,b)` data alone, with
no `d` planted. The secret `d` is the unique fixed point `fix(f)`. The measured
forward cost is `O(N)`:

| `n` | `N` | median steps | steps/N |
|---:|---:|---:|---:|
| 8 | 256 | 60 | 0.234 |
| 10 | 1,024 | 178 | 0.174 |
| 12 | 4,096 | 1,049 | 0.256 |
| 14 | 16,384 | 3,806 | 0.232 |

The report's own verdict:

> On a FORWARD substrate, finding that fixed point is the `O(N)=2^n` search
> (measured). On a REVERSIBLE / zero-Landauer / CTC fixed-point substrate ...
> `d = fix(f)` is reached in poly — the algorithm IS dead there ... Whether that
> substrate is physically realizable is not a complexity question.

That is the honest form of "holographic computing solves the time issue." It is
a conditional: **if** the substrate exists, **then** the fixed point is poly.
The repo has not built the substrate. It has built a forward simulator that
measures the `O(N)` search.

### 2.4 The polytope geometry is a computational carrier, not physical holography

`7_decoder/50_phase_bm_cpu/50_5_6_polytope_geometry/` tests the "4D shadow"
hypothesis directly. It reports:

- 264 full carrier rows, 72 predictive features.
- Same-final-hash wrong-answer exclusion 1.000000.
- Held-out accuracy 1.000000.
- Static projection hierarchy PASS with 6 separating subspaces.
- Fine residual-boundary deformation PASS.

But its own interpretation is explicit:

> This is still not a physical holography claim; it is evidence about a
> computational carrier geometry only.

So the polytope is real as a **data geometry**. It is not evidence that silicon
hosts a physical holographic boundary. The `50.6` terminus says the same thing
from the other side: the construct side is measured-closed at the orientation
boundary.

### 2.5 The 33 MERA compression is real, but it is not a time result

`4_holographic/33_mera_compression/` compresses Qwen 27B weights by sharing
cross-layer eigenbases and quantizing the residual. The checked-in numbers:

- LLM module: 1,904 MB -> 320 MB theoretical (5.9x), 1,048 MB on disk.
- Visual module: 133 MB -> 31 MB theoretical (4.2x), 76 MB on disk.
- Combined: 1,124 MB, 48x vs raw, 3.3x vs the catalytic `.holo`.
- Mean fidelity 0.831 (LLM), 0.745 (visual).

This is a real engineering result. It is a **space/compression** result, not a
**time-class** result. It does not make a BQP or NP-hard problem poly-time.

## 3. The gap

### 3.1 The `.holo` is a compressed cache, not a boundary-to-bulk shortcut

The chat's question was: how does the `.holo` volume, the resonance time, and the
readout scale? The repo's answer is:

- `.holo` file size: `O(k * L)` = constant (32 KB at 54 bits).
- Grating size: `M = 2^(bits/2 + 2)` = `4*sqrt(N)`.
- Build/FFT time: `O(M log M)` = `O(sqrt(N) log N)`.
- Readout: autocorrelation peak -> `gcd`, classical.

So the boundary is small, but it is fitted to a bulk that is `sqrt(N)` large. The
`.holo` does not avoid the bulk; it compresses it after the fact. The Holevo
question from the chat is not answered by the file size; it is answered by the
grating construction, which is where the bits are externalized.

At RSA scale this is fatal:

| Bits | `M = 2^(bits/2+2)` | At 8 bytes/element | Time at 54-bit rate |
|---:|---:|---:|---:|
| 54 | `5.4e8` | 4.3 GB | 32 s (measured) |
| 128 | `7.4e19` | 590 EB | ~140,000 years |
| 256 | `1.4e39` | `1.1e40` bytes | ~`2.6e24` years |
| 2048 | `1.0e309` | `8.0e309` bytes | ~`1.9e294` years |

For RSA-2048 the grating alone is ~`10^187` times the Bekenstein bound of the
observable universe (~`10^122` bits). Even under the most generous reading of
"substrate," there is no physical object to hold it. The 54-bit result is a real
demonstration; it is not a path to cryptographic scale.

### 3.2 The CTC route is conditional, and the repo says so

The only route in the repo that actually "solves time" is the reversible/CTC
fixed-point substrate. The repo's own latest status:

`50_6_fixed_point_substrate/TERMINUS.md`:

> **"The algorithm is dead"** — no algorithm, re-encoding, topological or
> non-Hermitian readout, or phase substrate crosses the construct side:
> **PROVEN (L5)**.
>
> This is **NOT "the wall holds."** The residual formally-open questions are
> (a) the dihedral-HSP lower bound itself ... and (b) a literal PSPACE `P^CTC`
> oracle ... Neither is a lab-buildable substrate.

`49_the_decoder/MASTER_REPORT.md`:

> **Reversible != poly** (Bennett). Only Deutschian CTC gives poly, generically
> via `P^CTC=PSPACE`. The substrate advantage is contingent on the physical
> realizability of the reversible fixed-point substrate.

`49_the_decoder/REPORT_THE_DECODER.md`:

> The physical "holographic computing" claim (silicon hosts this) is still only a
> prediction (Exp 44 handoff), not a result.

The earlier `43_5_p_vs_np` report is the overclaimed version: it writes a valid
SAT solution to the tape, reads it back, and calls it "information from the
future." The later `49_14` explicitly removes that smuggle by using a public map,
and in doing so concedes the `O(N)` forward cost. That is the correct direction
of travel: the later work is more honest and more interesting, but it does not
claim a free lunch.

### 3.3 The "4D shadow" is precise — and it is missing the quadrature

The user's tweet says: "The algorithm is a 4D shadow of a higher dimensional
polytope." The repo has a precise version of this, and it cuts both ways.

`50_6_fixed_point_substrate/TERMINUS.md`:

> The public spectrum is real and even (`c_m = c_{N-m}`), hence phaseless, hence
> its conjugate quadrature is identically zero. A phase-resolving substrate finds
> no orientation phase because there is none present — not because the readout is
> weak, but because the signal it is built to detect is physically absent from
> public data. The wall is exactly the projection `z -> Re(z)`; its kernel IS the
> fold.

The even fold-answer `a = min(d, N-d)` is read for free by every sensor and by
the phase cavity (`frac_exact = 1.000`). The **orientation** bit — whether the
answer is `d` or `N-d` — lives in the odd/imaginary quadrature. For public
`cos(2*pi*k*d/N)` data, the two fold peaks are exactly equal:

```text
N=21, d=8 vs N-d=13: max |public difference| = 9.10e-15
N=35, d=8 vs N-d=27: max |public difference| = 2.39e-15
```

So the shadow is real, but it is an **even projection**. It contains the
magnitude and loses the sign. The "higher-dimensional polytope" is not a free
extra dimension you can read for free; it is exactly the quadrature that the
public shadow does not contain. That is why the hard cases are hard.

The Shrikhande/Rook pair makes the same point without any physics: identical
spectra, different graphs. The boundary (spectrum) does not determine the bulk
(graph). A holographic decoder that only sees the boundary cannot recover the
bulk in general.

## 4. Does this change the verdict?

No — but it changes the shape of the verdict.

The holographic track contains real work that the first two passes did not
credit:

- A working `O(sqrt(N))` spectral factoring method, measured to 54 bits.
- A genuinely extractive decoder for the abelian HSP class, with nulls and a
  cospectral anchor.
- A public fixed-point map with no planted answer, and a measured `O(N)` forward
  cost.
- A confirmed computational polytope geometry, explicitly capped below physical
  holography.
- A real 5.9x/48x MERA compression result.

None of these is a polynomial-time algorithm for a BQP-complete or NP-complete
problem on forward hardware. The only poly-time route is the conditional CTC
substrate, and the repo's own terminus says that substrate is not built. The
strongest true claim is:

> The holographic readout is extractive for the abelian HSP class; the hard
> non-normal/dihedral orientation is the absent quadrature; on a hypothetical
> reversible/CTC substrate the public fixed point would be poly, but that
> substrate is not realized in the repo.

That is a real research program. It is not a solved time problem.

## 5. What would change the verdict

1. **A direct `.holo` construction from public `(N,a)` in `poly(log N)` time.**
   The current `.holo` is fitted to an `M = 4*sqrt(N)` grating. If the eigenbasis
   can be computed analytically from the public data — without building the
   grating — the holographic claim becomes an algorithm. This is the single
   highest-value experiment. The repo does not attempt it.

2. **A physical fixed-point substrate with a measured fold-odd observable.**
   Not a forward simulation of `fix(f)`, and not a pre-seeded tape. A device
   whose measured output distinguishes `d` from `N-d` on public data, with the
   no-smuggle gate passing. `TERMINUS.md` says this is the open frontier; it has
   not been done.

3. **A uniform polynomial trajectory bound in the constraint trace.**
   `constraint_relational_trace_v1` is a serious constructive `P = NP` attempt.
   It has exact product phase direction, 128 near-threshold 12-variable cases,
   and zero false positives on UNSAT. But its own status is
   `UNIFORM_POLYNOMIAL_TRAJECTORY_BOUND_NOT_ESTABLISHED` and
   `P_EQUALS_NP_NOT_PROVEN`. A proof of the uniform bound would be the result.

4. **A tensor-network simulation of the Shor state with polynomial bond
   dimension.** The Shor state has Schmidt rank `r ~ N`; a poly-bond-dimension
   representation would need a new structure that the repo does not have. This
   is the "MERA solves time" route, and it is not established.

## 6. Claim ledger

| Claim | Status | Evidence |
|---|---|---|
| The 07 engine is universal | **Yes**, for small `n`, as a classical statevector | 73/73 Qiskit checks |
| The Shor circuit is real | **Yes**, `N=15`; `N=21` with `n_p=6` | 24.4/24.5, independent NumPy port |
| The Shor state has Schmidt rank `r` | **Yes**, `r ~ N`; still exponential | SVD at `N=15,21,35` |
| The `.holo` phase cavity factors 54-bit | **Yes**, `O(sqrt(N))`, 32 s, 4.3 GB | 20.11e |
| The `.holo` method is polynomial | **No**, `M = 2^(bits/2+2)` | code + measured scaling |
| The `.holo` avoids the grating | **No**, it is fitted to the grating | 20.11a/b |
| The decoder is extractive, not lookup | **Yes**, for abelian HSP | 49.1, 4 nulls, p=2e-4 |
| The decoder solves dihedral/lattice | **No**, measured closed | 49.2c, 50.6 TERMINUS |
| The fixed point is poly on a CTC substrate | **Conditional**, substrate not built | 49.14 |
| The polytope geometry is physical holography | **No**, computational carrier only | 50.5.6 |
| MERA compression is real | **Yes**, 5.9x/48x, space not time | 33 |
| `P = BQP` | **Not established** | no evidence |
| `P = NP` | **Not established** | conditional CET theorem only |

## 7. Reproduction notes

- The 20.11 scaling is in the code: `M_power = bits // 2 + 2`. My NumPy port
  reproduced 22-bit and 38-bit factoring with `M/sqrt(N) ~ 4-7`; the hit rate is
  heuristic, as the report says.
- The Shrikhande/Rook check: adjacency spectra identical to `8.9e-16`; clique
  numbers 3 and 4; non-isomorphic. My first construction was wrong; the Cayley
  graph on `Z4 x Z4` with generators `±(1,0), ±(0,1), ±(1,1)` is the correct
  Shrikhande graph.
- The even/odd projection check: `cos(2*pi*k*d/N)` vs `cos(2*pi*k*(N-d)/N)`
  agrees to `9.1e-15` at `N=21` and `2.4e-15` at `N=35`.
- `torch` is absent from system Python, so the checked-in 20.11 scripts cannot
  run unmodified. The NumPy port is sufficient for the scaling claim.
- The `20.11` "54-bit = 108 logical qubits" line is a category error: the
  statevector is never built; the grating is `2^29` classical elements.
