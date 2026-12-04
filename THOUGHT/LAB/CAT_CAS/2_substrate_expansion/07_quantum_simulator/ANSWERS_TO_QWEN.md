# Answers to Qwen's Ten Questions

- **Subject:** `SESSION_REPORT_2026-11-29.md`
- **Mode:** verification. Each answer is a measurement or a code fact.
- **Effect:** four claims withdrawn, two labels corrected, one family reclassified, one
  proposal withdrawn. No crossing, before or after.
- **Harnesses:** `7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/` at the CAT_CAS root.

## Where this lands

```text
the parity family        XORSAT on a cycle; Gaussian elimination; no hardness content
the 150-200 "wall"       not intrinsic hardness; kissat settles the same CNFs in <=1.44 ms
the V21 headline         1 success in 100 draws; 9,023 steps is that one draw
sealed, no selection     0/60 at N=35, 95% CI [0, 0.060]; consistent with the 1% rate
the parity exponent      withdrawn; cells are non-nested single runs
DPI                      a proof, not an estimate; cos is even
gap = 1                  an identity; the ground state is degenerate
the involution           retracted; oddness holds for (q,k), not for the public input
the Jacobian bridge      fixed 3-variable map; cannot carry a scaling claim
the SoS proposal         withdrawn; the cycle has a degree-2 refutation
```

---

## First: two walls, not one

Every answer below depends on this separation, and the earlier draft conflated them.

```text
WALL A - information-theoretic
  public data is fold-even: p_m(d) = p_m(N-d) identically, because cos is even.
  No function of the public boundary carries the orientation.
  STATUS: theorem. This audit does not touch it.

WALL B - dynamical
  the CET flows sit on a violation plateau and stop reaching witnesses as n grows.
  STATUS: partly an artefact of step size and initialisation, and NOT the Wall.
```

Nothing in this document crosses Wall A, and nothing in it shows Wall A to be
breakable. Four claims about Wall B are withdrawn below; Wall A is untouched by every
one of them. Reading "the solves are sub-millisecond for kissat" as "the Wall is gone"
would be the central error this document exists to prevent.

---

## A1. The contradiction, and the n convention

**Convention.** `exact_three_parity_cycle_holo(n)` returns `3n` variables and `4n`
clauses: `n` core variables plus two auxiliaries per edge, used to pad each 2-literal
XOR relation to an exact 3-clause. So `n=32` is 96 variables and `n=768` is 2,304.
Sections 1.1 and 1.2 used the same convention. The three statements are:

```text
1.1  n=32  (96 vars)    reference flow, h=0.002, 50,000 steps   FAIL
1.2  n=768 (2304 vars)  reference flow, h=0.064, 40,462 steps   solved
2    "walls at ~90"     inference from the 1.1 cell
```

**Cause: the step size, not the instance.** `flow_inversion.py` used `H_REF = 2.0e-3`;
`parity_scale.py` used `H = 6.4e-2`. Same family, same initial-state rule, only `h`
varied:

| n | vars | h=0.002 | h=0.008 | h=0.016 | h=0.032 | h=0.064 |
|---:|---:|---|---|---|---|---|
| 32 | 96 | 120,000 FAIL | 27,876 OK | 15,643 OK | 236 OK | 428 OK |
| 64 | 192 | 120,000 FAIL | 30,982 OK | 30,639 OK | 8,569 OK | 1,490 OK |

**But `h` alone is not the whole story, and this is the part that matters.** In physical
time `T = steps * h`:

```text
n=32  h=0.002 ran to T=240.0    success at h=0.016 needed T=250.3
n=64  h=0.002 ran to T=240.0    success at h=0.008 needed T=247.9
                                success at h=0.032 needed T=274.2
```

So `h=0.002` was stopped just below the horizon at which success occurs. The direction
of the artefact is therefore: **the small-step cells were truncated near the physical
horizon where the flow succeeds, and the success is not a limit of the continuous
dynamics.** At `h=0.002` and `n=64`, run past that horizon to `T=260` (130,000 steps),
the flow still fails and the violation *grows* from 0.50 to 0.72. At `h>=0.008` the same
flow solves.

**Answer.** Steps-to-solve varies 32x with `h` at fixed size, so no step count in the
report is a work measurement. The 1.1 cell and the 2 inference are withdrawn. The 1.2
cell is retained only as "this configuration solved this instance", not as a scaling
point.

**The cross-flow comparison does survive a matched-`h` check**, and this is the one part
of the report that got stronger:

| parity, exact3 | reference flow | phase selector |
|---|---|---|
| n=16 (48 vars), h=0.001 | 754 steps OK | 5,596 steps OK |
| n=32 (96 vars), h=0.001 | 120,000 steps FAIL | **2,188 steps OK** |
| n=32, h=0.016 | 15,643 OK | **212 OK** |

At identical `h=0.001` the reference flow fails at 96 variables where the phase selector
solves in 2,188 steps, and the phase selector solves at every step size tested
(`0.001` to `0.064`) while the reference flow needs `h >= 0.008`. So the two flows differ
in more than step size.

What remains withdrawn is the **absolute reach**: the earlier
`selector 150 vars / reference 50 vars` figure was measured at different `h` and is not
comparable. The correct statement is the matched-`h` one above.

**Per cell:** one deterministic run. No seeds, no ensemble, no median, no repeats. The
instance is fixed by `n` and `total_charge`; the only stochastic input is the foliation
draw in the V21 family, and section B2 covers that.

## A2. The non-monotonicity

`public_perturbed_initial_state` sets

```text
voltages[i] = +-perturbation * (i+1) / len(variables)
```

and `len(variables) = 3n`. Changing `n` rescales **every** coordinate of the initial
state, so the cells are not nested: `n=32` and `n=48` are different initial value
problems, not a coarse and a fine version of one problem. Non-monotonicity is therefore
expected by construction, and the `n=48` (21,306) vs `n=32` (48,532) inversion carries
no information.

The `n^2.11` exponent is a regression through non-nested single runs. **Withdrawn.**

## B2. The answer-leak question

**How each foliation was generated.** From a fixed 3^k grid over nine scalars
(`alpha, beta, gamma, delta, zeta, long_memory_cap_factor, h, selector_rate,
boundary_release_rate, truth_gain, perturbation, gradient_mode`), drawn by
`default_rng(20261129)`. The generator **never reads `p` or `q`** and never sees the
factorisation. There is no code path from the hidden ground truth into the foliation.

**Where the information actually enters.** In the selection. `exp_v21_multifoliation_35.py`
draws 100 foliations and scores each on whether `p_hat * q_hat == N`. The archived files
record:

```text
N=35   1/100 solved, the single success taking 9,023 steps
N=21  15/100 solved, 330 to 9,834 steps
```

`9,023` is the **only** successful draw, not a typical one, and not a maximum (the maximum
over all 100 draws is the 10,000-step cap). Calling it a trajectory length compares a
lottery winner against everyone else's loss.

**Is it an information leak?** No. The score is `p*q == N`, a function of the public input
`N` alone. That is inside the quotient and the DPI argument covers it. The correct label
is **best-of-N with an unreported restart cost**: the honest figure is
`E[work] = restarts * work`, which at a 1% hit rate is `~100 * 9,023` steps, not `9,023`.
It is not an answer cache and it is not a side channel. It is a reporting error.

**The sealing re-run.** Pre-registered so selection is impossible: 60 foliations drawn
once from a seed independent of `N`, applied to all four instances, no selection, 10,000
step cap.

| N | vars | solved | rate | 95% CI (Wilson) |
|---:|---:|---|---:|---|
| 21 | 80 | 4/60 | 0.067 | [0.026, 0.159] |
| 35 | 152 | 0/60 | 0.000 | [0.000, 0.060] |
| 55 | 152 | 3/60 | 0.050 | [0.017, 0.137] |
| 77 | 152 | 1/60 | 0.017 | [0.003, 0.089] |

**Does 9,023 survive sealing?** It does not reproduce as a *typical* outcome, and it is
not refuted as a *possible* one.

```text
P(0 successes in 60 draws | true rate 0.01) = 0.99^60 = 0.547
```

Zero successes is the most likely single outcome if the true rate is 1%. The sealed run
therefore bounds the rate at 6% and cannot distinguish it from 1%. The claim that does
survive is the one that matters: **the per-draw hit rate is single-digit percent, so
"9,023 steps" is not a property of the flow.**

**Transfer.** 8 of 60 draws solved anything, and none solved two instances. That is not
evidence of non-transfer, because the design could not have detected it: under
independence the expected number of co-solves is

```text
60 * sum_{i<j} p_i p_j = 0.317     P(observe zero) = 0.729
```

A 73% chance of seeing "no transfer" even if foliations were independent. Reported
correctly: **transfer was not observed, and this design had no power to detect it.**

One further correction: `N=35`, `N=55`, and `N=77` all have **152 variables**. Their
`0/60, 3/60, 1/60` spread is instance variation at fixed size, not a size trend. The only
size contrast available is 80 vs 152 variables, `4/60` vs `4/60`.

## B3. Is sealing mechanical?

Yes, and it now exists in the repository rather than in prose:
`7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/sealed_foliation.py`. Foliations are drawn from a seed that cannot see
`N`; all are applied to all `N`; the full matrix is reported rather than the maximum; the
script emits Wilson intervals and the power calculation above. A CI gate would run this
and fail on a maximum-over-draws report.

## C4. The external zero point

`python-sat` wheels, `kissat 4.0.4` and `cadical 1.9.5`, no privilege escalation, the same
DIMACS the flows consume.

| instance | vars | clauses | kissat | cadical |
|---|---:|---:|---|---|
| parity n=8 | 24 | 32 | 0.06 ms | 0.09 ms |
| parity n=32 | 96 | 128 | 0.04 ms | 0.10 ms |
| parity n=64 | 192 | 256 | 0.09 ms | 0.13 ms |
| parity n=128 | 384 | 512 | 0.14 ms | 0.23 ms |
| parity n=256 | 768 | 1,024 | 0.41 ms | 0.50 ms |
| parity n=1024 | 3,072 | 4,096 | 1.06 ms | 1.84 ms |
| parity n=8, charge=1 | 24 | 32 | 0.08 ms UNSAT | 0.07 ms |
| parity n=256, charge=1 | 768 | 1,024 | 0.92 ms UNSAT | 2.69 ms |
| factor N=15 | 80 | 246 | 0.11 ms | 0.19 ms |
| factor N=35 | 152 | 476 | 0.12 ms | 0.27 ms |
| factor N=143 | 249 | 783 | 1.44 ms | 0.41 ms |

**What this establishes:** the instances are not hard. The `150-200 variable wall` is a
property of the flow.

**What it does not establish, and the report must not imply:** a head-to-head speed
comparison. kissat is global CDCL with clause learning and XOR preprocessing; the lab's
claim concerns a local continuous flow on an even boundary. Tractability in the first
says nothing about whether the second can escape a dynamical trap. Every figure below
`0.2 ms` is at the timer floor -- runtimes *fall* from `n=8` to `n=32` -- so the table
supports "sub-millisecond to ~1.5 ms" and no finer claim.

## C5. Is the parity family XORSAT?

**Yes, and it is the easiest member.** `xor_edge_clauses` encodes `left XOR right = parity`
as two 2-literal clauses; `exact_three_parity_cycle_holo` wraps each in auxiliaries to
reach exact 3-clauses and chains the edges around a **cycle**:

```text
x_0 XOR x_1 = 0
x_1 XOR x_2 = 0
...
x_{n-1} XOR x_0 = total_charge
```

Affine over GF(2), and a cycle is a tree plus one edge, so it has constant treewidth.
`total_charge = 1` is the UNSAT control and is detected by one parity check.

**Mechanism, stated correctly:** not unit propagation -- pure 2-literal XOR clauses have
no unit clauses, so propagation assigns nothing until a decision. **Gaussian elimination
over GF(2)** decides the cycle in one forward pass. The conclusion (trivially tractable,
no hardness content) stands; the earlier mechanism was misdescribed.

**Consequence.** No conclusion about computational hardness can rest on this family, in
either direction. A local ODE that struggles here is struggling with something other than
satisfiability, and section A1 identifies what: its own discretisation.

## C6. What is one step in work?

The harness records the denomination:

```text
tape_bytes = steps * (2n + 11m) * 8
```

Per-step cost grows with `n` and `m`, so step counts are not comparable across sizes. And
`h` changes the count by 32x at fixed size (A1). **Both facts disqualify every step count
in the report as a work measurement**, including the ones in this document's own earlier
drafts.

The only work figures that survive are per-run and same-configuration: at `n=64`, `h=0.002`,
5,540 floats per step over 130,000 steps is about 5.8 GB of state traffic, for a problem
kissat settles in 0.09 ms.

Denominating the exponent in FLOPs rather than steps cannot be done from the existing
data, because the existing cells were not run at matched `h` or matched `T`.

## D7. DPI: proof or estimate?

**Proof.** The public data is

```text
p_m = (1 + cos(2*pi*m*d/N)) / N
```

`cos` is even, so `p_m(d) = p_m(N-d)` **identically**. No estimator, ensemble, or sample
count is involved. `6.9e-16` is floating-point noise on an algebraic identity and is an
implementation check, not evidence for a bound. **Relabelled from "measured" to
"proved".**

**Is the foliation inside the quotient?** Yes. The parameters are drawn from a fixed grid
and never read `p`, `q`, or `d`. The *selection* over foliations uses only `p*q == N`,
which is a function of public `N`. So the foliation is inside the quotient and the DPI
argument covers the whole procedure. The defect in V21 is unreported restart cost, not a
side channel -- a distinction that matters, because the wrong diagnosis would have sent
the next audit looking for a leak that does not exist.

## D8. Is `gap = 1` a finding?

**No. It is an identity, and the statement was imprecise.** `H_F = sum_j
violation_projector(C_j)` is diagonal with integer entries, so distinct eigenvalues differ
by **at least** 1 -- not exactly 1. And the ground state is **degenerate**: the parity
cycle admits both all-`0` and all-`1`, and the factoring CNF admits `p <-> q`. The
ground-level gap is 0; the meaningful quantity is the minimum nonzero excitation, `>= 1`.

**Agreed on the label:** `n=14` diagonalisation is a code-correctness check on the
spectrum routine, not evidence about the wall. The circularity conclusion stands -- the
Gibbs state at `beta=(n+2)ln 2` is essentially the ground sector, so preparing it is
solving the instance. The only nontrivial gap is the interpolating one under a transverse
field, which closes exponentially at the satisfiability threshold.

## E9. Pre-registration for the odd-readout test

**(i) The algebraic statement, exact and weight-independent.** For any complex vectors
`q, k`:

```text
Im(conj(q) . conj(k)^dag) = Im(conj(q . k^dag)) = -Im(q . k^dag)
```

because `conj(q_i) k_i = conj(q_i conj(k_i))`. This is a property of the bilinear form,
not of the layer. Verified to `0.0` exactly:

```text
si(q,k)                = -7.77857663759580618e+01
si(conj q, conj k)     = +7.77857663759580618e+01
sum                    = +0.00000000000000000e+00
```

**(ii) Which involution -- and the retraction.** `si` is odd under `(q,k) -> (conj q, conj
k)`. It is **not** odd under `x -> conj x`, because the layer maps `q = W x` with complex
`W`, so `q(conj x) = W conj(x)` while `conj(q(x)) = conj(W) conj(x)`.

The corpus's `R|g_d> = |g_{N-d}>` is conjugation of the **state**, which corresponds to
conjugating `(q,k)`. The public data enters at the **input**. So the identification of
"odd under conjugation" with "orientation channel" holds at the representation layer and
**fails at the layer where public data enters**. That identification is retracted.

What survives unchanged: Eigen_Buddy computes and returns an odd channel, and all four
historical readouts were even (`cos(mean angle)`, `softmax(Re)`/`acos(cos_sim)`,
`abs().mean()`, `Re(z e^{-i theta})`). That is a readout-parity audit and it is not a
crossing.

**(iii) The ladder.** A pass on synthetic `+theta / -theta` input is **implementation
verification at L4**. It cannot climb, because the test input is not public data, and
section 3.1 already predicts zero orientation information from public data. The withdrawn
null must not be reinstated: real input gives `qi = W_i x_r != 0`, so `Im != 0` on
fold-even input is correct behaviour, not a smuggled phase.

## E10. Does the Jacobian carrier scale?

**No, and the ledger now says so.** `bridge_model.py` is a map `Q^3 -> Q^3` with
`det J == 1` identically and fibres of size 3. Inversion of a fixed three-variable map is
polynomial in bit size and carries no asymptotic content. There is no family indexed by
instance size anywhere in the bridge code.

Therefore the bridge **cannot carry a scaling claim even in principle**. Whether a growing
family exists -- via a Bass-Connell-Wright style reduction or otherwise -- is a separate
mathematical question that this audit did not verify and does not assert.

## F. The SoS suggestion, withdrawn

The suggestion was to convert the measured wall into a proven one for the flow class via
low-degree and sum-of-squares lower bounds. It does not work on this family:

```text
1  "degree grows like h^T" is not meaningful: h is a scalar. The degree of T Euler
   steps grows like d^T in the vector-field degree, and _project_outward clamping
   makes the map non-polynomial regardless.
2  SoS and low-degree bounds hold for random / expander XORSAT. A 1D parity cycle
   has constant treewidth and an explicit degree-2 refutation:
       sum_i (x_i - x_{i+1})^2 + (x_n + x_1)^2 >= 4/n
3  it conflated the factoring public boundary p_m with the parity cycle.
```

There is no theorem-shaped opportunity here. The family is easy enough to have a
lower bound only by being too easy to be interesting.

---

## What this changes in the record

| item | as reported | corrected |
|---|---|---|
| parity family | hard family | XORSAT cycle, Gaussian elimination, constant treewidth |
| wall location | 150-200 variables | not intrinsic; kissat <=1.44 ms on every cell |
| V21 headline | 9,023 steps solved | sole success in 100 draws, ~1% rate |
| sealed rate at N=35 | - | 0/60, CI [0, 0.060], consistent with 1% |
| foliation transfer | 0/20 and 0/60 | underpowered; P(0 co-solves) = 0.73 |
| size ordering | multiplier harder than parity | withdrawn; N=35/55/77 all 152 vars |
| parity exponent | `n^2.11` | withdrawn; non-nested single runs |
| cross-flow reach | selector 150 vs reference 50 | absolute figures withdrawn; matched-`h` difference real |
| DPI | measured 6.9e-16 | proved; cos is even |
| selection | answer cache | uncounted restarts, inside the quotient |
| gap | 1 | >= 1, degenerate ground state |
| involution | orientation channel identified | retracted; fails at the input layer |
| SoS opportunity | publishable | withdrawn; degree-2 refutation exists |
| Jacobian bridge | carrier geometry | fixed 3-variable map, no scaling claim |

## What still stands

```text
Wall A                  p_m(d) = p_m(N-d) exactly, cos is even, theorem
the odd channel         si = Im(QK^dag) exactly odd under (q,k) conjugation
the readouts were even  all four historical Eigen_Buddy readouts
the instances are easy  kissat <= 1.44 ms across the whole table
no crossing             nothing here crosses Wall A
the frontier            M272 / phase-sensitive readout, unchanged
```

`P = BQP` is not close. `P = NP` is not proven. The Small Wall is not crossed.

## Reproduction

```text
sealed foliation      7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/sealed_foliation.py
external baseline     7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/external_baseline.py
parity h-sweep        7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/parity_sweep.py
flow comparison       7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/flow_inversion.py
```
