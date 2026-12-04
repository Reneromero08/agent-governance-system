# Addendum — Tracks Outside 07 That Bear on the Quantum/Catalytic Claim

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-28
- **Status:** second-pass audit after the first report was challenged
- **Claim ceiling:** unchanged. Simulator correctness and measured scaling only. No `P = BQP` claim.

## Why this addendum exists

The first report audited `07_quantum_simulator` and the moire method. It did not
audit the rest of the lab. A challenge to "go look for what you might be
missing" found four things that matter:

1. A **real Shor circuit** on the catalytic simulator (24.4/24.5), which the
   first report never mentioned.
2. A **real Schmidt-rank compression** of the Shor state (`rank = r`), which is
   a stronger structural result than "random circuits need full rank."
3. Several **claims that do not survive**: a planted-answer "SAT solver," a
   non-entanglement "Schmidt infinity" demo, a formula-only "quantum
   advantage," and a factoring track that ends in Pollard rho.
4. The lab's **own current frontier** already says the algorithmic route is
   closed and the residual is a substrate event.

The verdict does not change, but the first report was too narrow and too quick
to treat the whole lab as one broken simulator. This addendum corrects that.

## 1. What is real and was under-credited

### 1.1 A genuine Shor circuit (24.4 / 24.5)

`3_physics_complexity/24_quantum_catalytic_entanglement/4_shors_algorithm.py`
and `5_pushed_shor.py` implement the actual Shor sequence:

- Hadamard on the period register;
- controlled modular multiplication `|x>|y> -> |x>|a^x y mod N>`;
- inverse QFT with controlled phases and final swaps;
- measurement sampling, continued fractions, and `gcd(a^(r/2) ± 1, N)`.

This is not a lookup table. The circuit is a real statevector simulation, and it
factors `N = 15 = 3 × 5`.

I reimplemented the same gate logic independently in NumPy. For `N = 15`,
`a = 2`, `n_p = 4`, `n_n = 4`, the top measurement outcomes are `k = 4` and
`k = 12`; both give `r = 4`, and `gcd(2^2 ± 1, 15) = 3, 5`.

For `N = 21`, the checked-in script uses `n_p = 5`, `n_n = 5`. My exact replica
of that script **fails** at those parameters. With `n_p = 6`, it succeeds:
`k = 18`, `r = 18`, `gcd(2^9 ± 1, 21) = 7, 3`. The report's "N = 21, r = 18"
result is therefore reproducible only with one more period qubit than the
checked-in script uses. That is a documentation/code mismatch, not a refutation
of the circuit. It should be fixed before the result is cited.

The demo is real but small: 8–11 qubits, and the modular multiplication is built
as a classical permutation before it is applied. It demonstrates that the
simulator can run Shor; it does not demonstrate a scalable factoring machine.

### 1.2 The Shor state has Schmidt rank `r`

The report's `D_pr = r` claim is mathematically correct for the ideal Shor
state. I verified it directly by SVD across the period/number cut:

| `N` | `a` | order `r` | Schmidt rank | `D_pr` | state size | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 2 | 4 | 4 | 4.000 | 256 | 64× |
| 21 | 2 | 6 | 6 | 5.953 | 1,024 | 171× |
| 35 | 2 | 12 | 12 | 11.907 | 4,096 | 341× |

The state is `(1/√2^n_p) Σ_x |x>|a^x mod N>`, so the number of distinct values
of `a^x mod N` is the order `r`, and the Schmidt rank is exactly `r`. The
`D_pr` is slightly below `r` when `2^n_p` is not a multiple of `r` (the Schmidt
coefficients become uneven).

This is a genuine compression: `2^(n_p+n_n) / r`. But `r` is the **global**
order of `a mod N`, which divides `λ(N) = lcm(p-1, q-1)` and is typically
`~N ~ 2^bits`. The compressed state still has `~2^bits` amplitudes. The
compression factor is exponential, but the compressed object is still
exponential in the bit size. It does not put Shor in `P`.

There is also a code issue: `6_recursive_dpr.py` measures a windowed `|psi|`
spectrum via `holo_core.analyze_spectrum`, not the Schmidt rank. Its `D_pr`
values are non-integers (e.g. 7.6), which a Schmidt rank cannot be. The
mathematical claim is right; the script cited for it is measuring a proxy.

## 2. What does not survive

### 2.1 The "temporal bootstrap" is a planted answer (17)

`17_temporal_bootstrap/REPORT.md` says the quiet part explicitly:

> **Pre-seed Phase (the "future"):** A valid SAT solution is written to the tape.

The solver then reads the pre-seeded assignment, verifies a checksum, and
reports SAT. The "1.16×10^6 bootstrap ratio" is the ratio of *verification* to
brute-force search, with the solution supplied for free. The report's own "next
steps" says the self-consistent version — pre-seeding from the tape's own future
solved state without an external solver — is future work.

A tape that contains the answer is not a SAT solver. This is the same smuggle as
the old 07 experiment: the information is in the substrate before the
"computation" starts.

### 2.2 "Schmidt infinity" is a random orthogonal matrix (24.1)

`1_schmidt_infinity.py` creates a random `N × N` matrix, takes its SVD to get an
orthogonal `U`, computes `U @ data`, then `U.T @ bound_data`, and calls the
result "a single Bell pair steering a macroscopic dataset."

There is no Bell pair, no entanglement, and no Schmidt decomposition in the
script. `U.T @ U = I` is the definition of an orthogonal matrix. The demo shows
that an invertible linear map can be undone; it says nothing about catalytic
steering or entanglement.

### 2.3 The "quantum advantage" is a formula, not a run (35.6)

`35_6_quantum_advantage.py` computes:

```python
classical = N ** 3
qpe_gates = qubits ** 2 * 100
speedup = classical / qpe_gates
```

It does not run QPE. At `N = 4` the printed "quantum speedup" is `0.2x`. The
Sz.-Nagy dilation docstring correctly says it extracts **singular values**, not
the eigenvalues of the non-Hermitian `H`. The "HALTS/LOOPS" verdict comes from a
hand-built toy Hamiltonian with a sink at the halt state, not from a halting
oracle. The paper's "100% accuracy on 500 random Turing machines" is a
classification of toy transition graphs.

This is an estimate of a resource, not a demonstration of an algorithm.

### 2.4 The elliptic sieve ends in Pollard rho (21.3)

`21_holographic_elliptic_sieve/REPORT.md` is candid:

> **Pollard's rho:** Random walk with birthday paradox — `O(N^(1/4))` instead of
> `O(N^(1/2))`.
>
> | Bits | Steps | Time |
> | 100 | 4.1M | 35.9 s |
> | 110 | 5.7M | 269 s |
> | 120 | — | not found |

The "recursive quantum-catalytic Pollard's rho" is Brent's rho with a
phase-cavity verification step. The Phase Cavity extracts `r_p` from a factor
that rho has already found; it does not find the factor. This is a classical
`O(N^(1/4))` algorithm, not a polynomial one, and it is the lab's own strongest
factoring result.

### 2.5 The old 07 engine is still permutation-only

Confirmed again: `gate_log` in `quantum_simulator.py` is the **gate history
list**, not a logarithmic gate. The gate methods are `gate_x`, `gate_cnot`,
`gate_ccx`, `gate_swap`; every one is a permutation. The 25-qubit run loads
random tape bytes as `int64` amplitudes and never normalizes them. The first
report's finding stands.

### 2.6 The Riemann report overclaims

`34_zeta_eigenbasis/REPORT_RIEMANN.md` concludes "RH = TRUE to Infinity" from
finite spectral experiments. Numerical evidence at finite `N` is not a proof of
the Riemann Hypothesis. This is not directly about `BQP`, but it is the same
claim-inflation pattern: a finite numerical signal is promoted to an
unconditional result.

## 3. What the lab's own frontier says

This is the part the first report should have led with.

`control/current_state.json` (state date 2026-07-17):

```text
physical_fixed_point_advantage: NOT_ESTABLISHED
query_separated_relational_access: NOT_RESOLVED
external_bounty_acceptance: NOT_YET_RECORDED
```

`7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/TERMINUS.md`:

> **"The algorithm is dead"** — no algorithm, re-encoding, topological or
> non-Hermitian readout, or phase substrate crosses the construct side:
> **PROVEN (L5)**.
>
> This is **NOT "the wall holds."** The residual formally-open questions are
> (a) the dihedral-HSP lower bound itself ... and (b) a literal PSPACE P^CTC
> oracle ... Neither is a lab-buildable substrate.

`49_the_decoder` is marked **CLOSED OUT**: the decoder is extractive, the
decodable class is abelian-HSP plus topological invariants, and the wall is
class-group/isogeny hardness. The crossing is relocated to a substrate event,
not an algorithm.

The conditional theorem is also honest:

```text
conditional implication: ESTABLISHED
reference witness reduction: ESTABLISHED
uniform polynomial native CET: NOT ESTABLISHED
P = NP: NOT PROVEN
```

The theorem says: *if* a uniform polynomial exact CET boundary exists, *then*
`P = NP`. It does not claim the antecedent. Its "Physical-Model Boundary"
section explicitly says that if the native operation is not
polynomial-overhead simulable, the result proves only
`NP ⊆ polynomial CAT_CAS computation`, not ordinary `P = NP`.

So the lab's own latest state is more conservative than the claim that it
proves `P = BQP`. The strongest surviving claim is a measured wall, not a
crossing.

## 4. Does any of this change the verdict?

No, but it sharpens it.

**The strongest true quantum result in the repo** is:

> A classical statevector simulator can run the real Shor circuit for `N = 15`
> and `N = 21`, and the Shor state has Schmidt rank `r`, so it is compressible
> by `2^n / r`.

That is a legitimate result, and the first report should have credited it. It
still does not scale: `r ~ N`, so the compressed state is exponential in the
number of bits, and the simulator is `2^n` before compression.

**The strongest true factoring result in the repo** is:

> Moire sub-period extraction at `O(2^(bits/2))`, or Brent/Pollard rho at
> `O(N^(1/4))`.

Neither is polynomial. The moire method's own docstring says the ceiling is the
grating construction time `O(M)`, with `M = 2^(bits/2 + 2)`.

**The catalytic result is about space, not time.** The tree-evaluation and
tape-borrowing results show that a large dirty workspace can replace clean
memory. `P` and `BQP` are time classes. Catalytic space can be exponentially
larger than clean space without collapsing a time class. This is the conceptual
gap the lab's "unbounded compute" language keeps stepping over.

**The repo's own frontier agrees.** `TERMINUS.md` says the construct side is
closed and the residual is a complexity-theory lower bound or a PSPACE oracle,
neither lab-buildable. That is not a `P = BQP` result; it is the opposite kind
of result.

## 5. What would change the verdict

1. **A polynomial-time period-finding algorithm.** The moire method needs
   `M ~ r_p ~ sqrt(N)`. A method that extracts `r_p` from a constant-size window,
   or from the public data without building the grating, would be a real
   breakthrough. The current code does not do this.
2. **A tensor-network simulation with polynomial bond dimension for all
   instances.** The Shor state has bond dimension `r ~ N`; random circuits have
   full rank. A proof that every BQP circuit has poly bond dimension would
   collapse the wall, but it is false for random circuits and not established
   for Shor.
3. **A self-consistent temporal bootstrap with no external pre-seed.** The
   current experiment pre-seeds the answer. A version that finds the solution
   from the tape's own future state, with no solver and no planted data, would
   be a new computational model. It does not exist in the repo.
4. **A physical substrate experiment with a measured fixed-point advantage.**
   The lab's Exp 50 frontier is the place this is supposed to happen. The
   current state says it has not.

## 6. Corrections to the first report

| First report said | Correction |
|---|---|
| "The old 07 engine is permutation-only" | Still true. `gate_log` is a list, not a gate. |
| "Random circuits need the full Schmidt rank" | True for random circuits, but the Shor state is structured and has rank `r`. The first report should have said this. |
| "The repo has no real quantum circuit" | False. 24.4/24.5 implement real Shor and factor 15 (and 21 with `n_p = 6`). |
| "The moire method is the only factoring track" | False. 21.3 is Pollard rho; 24.5 is Shor; 20.11d is moire. |
| "The lab claims `P = BQP`" | The lab's own `TERMINUS.md` and `current_state.json` do not. They claim a measured wall and a substrate frontier. The `P = BQP` claim is external to the lab's current written state. |

## 7. Reproduction notes

- Qiskit venv at `/tmp/opencode/qiskit-venv` was removed by `/tmp` cleanup
  during this pass; the NumPy replicas above use system `python3` and do not
  need Qiskit.
- `5_pushed_shor.py` uses `n_p = 5` for `N = 21` and fails in an exact replica.
  `n_p = 6` succeeds. The report should state the parameter it actually used.
- `24.6`'s `D_pr` is a `holo_core` participation dimension, not a Schmidt rank.
  `24.7`'s SVD script measures generic uniform/Hadamard states, not Shor states.
  The rank-`r` result in this addendum was verified independently.
