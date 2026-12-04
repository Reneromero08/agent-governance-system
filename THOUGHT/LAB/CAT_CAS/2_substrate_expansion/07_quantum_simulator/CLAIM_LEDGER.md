# Claim Ledger - 07_quantum_simulator

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Base:** `4866d1764`
- **Authority:** `MISSION.md`, `AGENTS.md`, `CAT_CAS_OS.md` section 5 (claim hierarchy)
  and section 11 (roadmap status rules), `control/current_state.json`
- **Written:** 2026-11-29
- **Purpose:** fix the claim level and task class of every result in this directory
  so that the V-line is no longer read as frontier evidence

## 0. Why this file exists

The V14-V29 reports were being cited as progress toward the mission. They are not.
They are calibration and evidence audit inside a branch whose registered purpose is
simulator verification. This file writes that classification down in the lab, at the
path an auditor will actually open, instead of leaving it in a report footer.

The rule this file enforces:

```text
Nothing in 07_quantum_simulator is flagship_compute evidence.
No result here advances C3, C4, or C5.
The registered claim ceiling of this branch is verification only.
```

## 1. Registration and scope drift

`BRANCH_STATE.json` registers this branch as:

```text
mission_rung: EXP01
task_class:   evidence_audit
purpose:      Verify the 07 quantum simulator as a universal statevector engine,
              cross-validate it against Qiskit, and audit the catalytic/entropy
              claims with measured scaling and null controls.
claim_ceiling: Verification only. No P=BQP claim, no general BQP simulation claim,
              no physical entropy-resource claim, no quantum-hardware comparison claim.
```

V14-V18 stay inside that purpose. **V19-V29 do not.** They are factoring and
period-finding experiments (Tseitin multiplier SAT, foliation sweeps, character
ladder, Gauss period, QEMU dimension audit). Factoring is not EXP01, and it is not
covered by the registered purpose above.

That is scope drift and it is recorded here rather than quietly absorbed. The
consequence is bounded: under `MISSION.md` the fatal-substitution rule already
disqualifies this style of work from flagship status, so the drift cannot have
inflated a capability claim. It did inflate the narrative, which is what this file
corrects.

## 2. The one cross-cutting result that is load-bearing

Everything in this directory that matters reduces to a single measured statement:

```text
The public data is fold-even. d and N-d produce identical public observations,
and no classical post-processing of that data recovers the orientation.
```

Measured here across independent carriers, all agreeing to roughly 1e-14 to 1e-16:

| Carrier | Report | Measured symmetry |
|---|---|---|
| Cavity QED even drive | `REPORT_SUBSTRATE_MODELS.md` | overlap `0.5/0.5`, `Im/Re = 0` |
| PCM delay line | `REPORT_SUBSTRATE_MODELS.md` | `phi=0` even to `6e-14` |
| Spin echo | `REPORT_SUBSTRATE_MODELS.md` | Hahn echo `~1e-15` |
| Exceptional point (PT dimer) | `REPORT_RULIAL_OBSERVERS.md` | byte-identical profile, isospectral under `gamma -> -gamma` |
| Spontaneous symmetry breaking | `REPORT_RULIAL_OBSERVERS.md` | branch is `sign(h_z)`, identical for `d` and `N-d` |
| Multiway functional graph | `REPORT_RULIAL_OBSERVERS.md` | spectra and winding identical, chiral area cancels |
| Wilson loop / bundle | `REPORT_GAUGE_NONLINEAR_ENTANGLEMENT.md` | `W=1` both cycles, determinant `1.000000` |
| Cross-Kerr | `REPORT_GAUGE_NONLINEAR_ENTANGLEMENT.md` | identical to `2e-16`/`3e-15` |
| Entanglement spectrum | `REPORT_GAUGE_NONLINEAR_ENTANGLEMENT.md` | identical to `2.8e-16`/`2.1e-15` |
| Delay-line self-homodyne | `REPORT_SECTION_GENERATOR.md` | real state gives phase `0` for both |

This is an independent, multi-carrier confirmation of the lab's existing
`information-law boundary` in `SMALL_WALL_STATE.md` and of
`FINITE_QUERY_EQUIVALENCE_ACCEPTED` in the August bridge package.

It **supports an existing blocker**. It does not advance a rung, and it does not
open a new one.

## 3. Per-experiment ledger

Levels are `CAT_CAS_OS.md` section 5. Status is `CAT_CAS_OS.md` section 11.
"Controls" means a null that could have killed the claim.

| ID | Bounded claim | Level | Status | Task class | Controls | Does not establish |
|---|---|---|---|---|---|---|
| V14 | Random and structured phase ramps have equal hit rate; total cost `O(N^2.5)` | L4 | DONE | calibration | structured vs random | any factoring advantage |
| V15 | 10,000 catalytic reuse cycles, restoration `1.4e-14` to `1.1e-13`, hit rate unchanged | L4 | DONE | calibration | reuse-count invariance | restoration as a compute resource |
| V16 | Continued fraction of `j/N` returns `N`, not `r_p`; failure elimination vs random | L5 | DONE | evidence_audit | random baseline | a period-finding algorithm |
| V17 | Primal `q` restored to `1.665e-16`; momentum grows `1.783e-2`/step, projected `2.563e15` | L3 | DONE | calibration | none beyond restoration | a polynomial catalyst |
| V18 | Bennett tape restoration `8.327e-17` mean, `5.551e-17` std, tape fully consumed | L4 | DONE | enabling_infrastructure | replay vs no replay | compression; tape is 1:1 |
| V19 | `N=15` SAT: 80 vars, 246 clauses, 2,773 steps, witness `5x3`, `63.58 MB` | L3 | DONE | calibration | encoding verified | scaling, or competitiveness |
| V20 | CPU-saturation load test (`0,2,4,8` workers) | L0 | **OPEN** | calibration | not run | anything |
| V21 | `N=21` 15/100 min 330 steps; `N=35` 1/100 at 9,023; cross-N transfer 0/20 | L4 | DONE | calibration | transfer as null | a portable observer |
| V22 | Stable class `1/30, 0/30, 0/30` vs random `1/10, 1/10, 0/10`, CIs overlap | L4 | DONE | evidence_audit | random foliation | that no selector exists |
| V23 | Fast trajectory `k95=2, top1=0.906`; slow `k95=1, top1=0.979`; rank does not separate | L4 | DONE | calibration | slow control | a selector |
| V24 | Rank trigger falsified (`sigma` ratio median 1, `tau=10` fired `0/1/3`); restore `145 -> 1`; near-solutions `21-40` flips | L4 | DONE | calibration | tangent ratio, locked-residual enumeration | a controller that factors |
| V25 | Spectral objective aligned `30/30`; pointwise residual 282 minima; spectral budget measured | L4 | DONE **corrected** | calibration | random-start basins | a fast algorithm |
| V26 | Jacobi free; square-root oracle factors `5/5`; `phi(N)` factors closed form; `k`-th power needs `gcd(k,p-1)` | L5 | DONE | evidence_audit | reconstruction from factors | that no character functional exists |
| V27 | Index not a function of N (`7/10`); `\|tau\| = sqrt(N)`; order suffices `32/32` | L5 | DONE | evidence_audit | factor-blind Gauss sum | any opening of the Gauss route |
| V28 | Cross-Kerr commutator exactly `0`; V11 96-dim vs 16,384 needed; simulated QPE `6/6` at `4.2-22.6x` the classical cost | L4 | DONE | calibration | commutator, dimension audit, cost baseline | anything about physical hardware |
| V29 | Autocorrelation budget `M/r = 1.25-3.00`; scanner cost `min(r_p,r_q)`; Exp 49.14 forward cost correction | L4 | DONE | evidence_audit | background-lag null | a sublinear sampler |

Notes on the two entries that are not simply DONE:

- **V20 is OPEN.** The script exists; the run never happened. It must not be cited
  as a result, including in aggregate counts.
- **V25 is DONE but corrected.** Its headline `M_min ~ N^1.516` was an artifact of
  the continued-fraction readout. The correction is in section 4 and is now the
  authoritative number for this branch.

## 4. Corrections now binding on this branch

These supersede the corresponding statements in the original reports.

```text
V25   M_min ~ N^1.516        WRONG as stated
      cause                  continued-fraction readout, which needs M > r^2
      correct                autocorrelation readout needs M/r = 1.25-3.00
                             (median ~1.5, 29/32 instances)
      consequence            V25 loses to rho by 10^11-10^21, not by 10^21-10^27;
                             the "loses to trial division" conclusion is unchanged

V21   clause order coordinate  NO-OP
      evidence               330 steps under three different clause permutations
      cause                  the derivative scatters with np.add.at
      consequence            the "permuted" coordinate carried no information;
                             the V21 parameter draws remain valid

V29   Exp 49.14 forward cost   O(N) as labelled is verify CALLS, not work
      correct                O(N^1.5) as written (each verify is O(sqrt N)),
                             O(N log N) via a single DFT over all candidates
      consequence            the exponential conclusion is unchanged; the label was wrong
```

### 4.4 Corrections added 2026-11-29 (later session)

Three further corrections, recorded in `SESSION_REPORT_2026-11-29.md`:

```text
cross-flow comparison   WITHDRAWN
  the V21/V22 claim "multiplier fails at 80 vars while parity succeeds at 2304"
  compared polynomial_phase_selector_flow (V19) against self_organizing_clause_flow
  (parity runs). On the phase selector the multiplier solves in 298 steps at
  80 vars while parity needs 48,532 at 96. The claim is backwards for that flow.

parity exponent         REFERENCE-FLOW-ONLY
  n^2.11 was measured on self_organizing_clause_flow. The phase selector walls at
  n=64 (192 vars). Neither exponent is a property of the mechanism.

Jacobian counterexample NOT DISCOVERED HERE
  the bridge's map has det J = 1 and a 3-point fiber, verified exactly, but
  README.md already cites the source (MathOverflow 513387, arXiv 2607.20210)
  and the audit already states JACOBIAN_COUNTEREXAMPLE_NOT_COMPUTE_ADVANTAGE_BY_ITSELF
```

### 4.5 External audit, 2026-11-29 (full answers in `ANSWERS_TO_QWEN.md`)

Two audits were run: ten questions from Qwen against
`SESSION_REPORT_2026-11-29.md`, then a hostile review of the response by
`gemini-4-hydrogen-xhigh`, which returned UNSOUND on the first draft. The
binding findings are below. Every one is a measurement or a code fact.

```text
parity family is XORSAT          ACCEPTED
  exact_three_parity_cycle_holo builds a cycle of XOR edges, x_i XOR x_{i+1} = parity,
  3n variables, 4n clauses after auxiliary padding. Affine over GF(2), constant
  treewidth, decided by Gaussian elimination. No hardness content in either direction.
  (Mechanism corrected: unit propagation does nothing on pure 2-literal XOR clauses.)

external zero point              MEASURED, the wall has no units of significance
  kissat 4.0.4 / cadical 1.9.5 on the exact CNFs:
    parity n=64   (192 vars)   0.09 / 0.13 ms
    parity n=1024 (3072 vars)  1.06 / 1.84 ms
    factor N=35   (152 vars)   0.12 / 0.27 ms
    worst cell in the table    1.44 ms
  Every figure below 0.2 ms is at the timer floor, so the supportable claim is
  "sub-millisecond to ~1.5 ms", not a precision figure. This debunks instance
  hardness. It is NOT a head-to-head baseline: kissat is global CDCL, the claim
  concerns a local continuous flow on an even boundary.

V21 headline                     WITHDRAWN
  "N=35 solved in 9,023 steps" is the SOLE success in 100 draws, not a maximum
  (the maximum is the 10,000-step cap) and not a trajectory length. Archived:
  1/100 at N=35, 15/100 at N=21.
  The generator never reads p or q. The score p*q == N uses public N only, so this
  is INSIDE the quotient. Correct label: uncounted restarts, E[work] ~ 100 * 9,023.
  It is a reporting error, not an answer cache and not a side channel.

sealed re-run, no selection     MEASURED
  60 foliations from a seed independent of N, applied to all four instances:
    N=21  4/60  CI [0.026,0.159]      N=55  3/60  CI [0.017,0.137]
    N=35  0/60  CI [0.000,0.060]      N=77  1/60  CI [0.003,0.089]
  P(0/60 | true rate 0.01) = 0.547, so the sealed run is CONSISTENT with the 1%
  rate and bounds it at 6%. It does not refute 9,023 as a possible draw.
  Transfer: 8 of 60 solved anything, none solved two. Under independence the
  expected co-solves is 0.317 and P(observe zero) = 0.729, so this design had no
  power to detect transfer. Report "not observed", not "does not transfer".
  N=35/55/77 all have 152 variables; their spread is instance noise at fixed size.

parity cells are not commensurable    ACCEPTED
  public_perturbed_initial_state scales every voltage by (index+1)/len(variables)
  and len(variables) = 3n, so changing n changes every coordinate. Cells are not
  nested; one deterministic run per cell, no seeds, no ensemble. The n^2.11
  exponent is withdrawn.

cross-flow reach                   ABSOLUTE FIGURES WITHDRAWN, DIFFERENCE REAL
  flow_inversion used h=0.002, parity_scale used h=0.064. At matched h=0.001 the
  reference flow fails at n=32 (96 vars, 120,000 steps) while the phase selector
  solves in 2,188 steps, and the selector solves at every h tested from 0.001 to
  0.064 while the reference flow needs h >= 0.008. So the flows differ in more
  than step size, but "selector 150 vars vs reference 50" was measured at
  different h and is withdrawn.

DPI                              PROVED, NOT MEASURED
  p_m = (1 + cos(2*pi*m*d/N))/N is even in d because cos is even, so
  p_m(d) = p_m(N-d) identically. The 6.9e-16 is float noise on an identity.

gap = 1                          IMPRECISE, CORRECTED
  H_F is diagonal with integer entries, so distinct eigenvalues differ by AT LEAST
  1, not exactly 1, and the ground state is degenerate (parity cycle: all-0 and
  all-1; factoring: p <-> q). The minimum nonzero excitation is >= 1. The n=14
  diagonalisation is a code-correctness check, not a fact about the wall.

the involution identification     RETRACTED
  si = Im(Q K^dag) is exactly odd under (q,k) -> (conj q, conj k), verified to 0.0.
  It is NOT odd under x -> conj x when W is complex, because q = W x gives
  q(conj x) = W conj(x) while conj(q(x)) = conj(W) conj(x). Public data enters at
  the input, so "odd under conjugation" does not imply "orientation channel".
  What survives: the odd channel exists, and all four historical readouts were even.

the SoS proposal                 WITHDRAWN
  Low-degree and SoS bounds hold for random/expander XORSAT. A 1D parity cycle has
  constant treewidth and an explicit degree-2 refutation:
  sum_i (x_i - x_{i+1})^2 + (x_n + x_1)^2 >= 4/n. "Degree grows like h^T" is not
  meaningful: h is a scalar.

Jacobian bridge                   FIXED MAP, NO SCALING CLAIM
  bridge_model.py is Q^3 -> Q^3 with det J == 1 and fibres of size 3. Inversion of
  a fixed three-variable map is polynomial in bit size. No family exists in the
  code, so the bridge cannot support a scaling claim even in principle.
```

The reference flow also carries a defect found during this audit: `short_memory` is
initialised at 1.0, its derivative points outward, and `_project_outward` returns 0, so
`(1 - short)` is identically zero and the rigidity term is multiplied by zero for the
whole run. Setting `short0 = 0.5` is NOT a fix: measured at n=64, short saturates at 1.0
by step 100, so it is a 100-step pulse that helps n=16 and n=32 and not n=64. n=64 also
fails when run to T=260, past the horizon where the small step was previously truncated.
The wall at n=64 is dynamical, not this bug.

## 5. Citation rules

A future audit may cite this directory for:

```text
the fold-even information law, measured across 10 independent carriers
the readout budget of the autocorrelation estimator, M/r = 1.25-3.00
the closure of the natural character ladder (Jacobi free, sqrt and phi equivalent
  to factoring, k-th power requiring the factors)
the Gauss-period index not being a function of N
the QEMU carrier being abelian and dimensionally below the register it would need
the scanner cost being the smallest sub-period
```

A future audit may **not** cite this directory for:

```text
any advance toward C3, C4, or C5
a portable fast observer
a sublinear sampler for the global transform
physical fixed-point advantage
a Small Wall crossing
P = BQP, P = NP, or any complexity-class collapse
catalytic restoration as a compute advantage
any DPLL-relative speedup as evidence of algorithmic merit
```

The DPLL exclusion deserves its own line. V24 compared the SAT flow against DPLL and
reported DPLL times as a baseline. DPLL on a Tseitin multiplier is a weak factoring
baseline: trial division solves every instance used in V19-V24 in at most 42
operations. Any speedup stated relative to DPLL in this directory is a speedup over
the wrong reference and must not be quoted.

## 6. Status summary

```text
track:                    07_quantum_simulator
registered task class:    evidence_audit
observed task classes:    calibration, evidence_audit
flagship results:         0
advances toward C5:       0
independent confirmations
  of an existing blocker: 1  (fold-even information law)
open experiments:         1  (V20)
corrected claims:         3  (V25 budget, V21 clause order, V29 forward cost)
claim ceiling:            unchanged, verification only
```

The correct reading of V14-V29 is not "the lab found and lost the frontier". It is:
a parallel track spent fifteen passes independently re-deriving the obstruction the
main line had already formalized, and then measured three useful calibration numbers
against it. That is worth keeping. It is not worth promoting.

## 7. Relation to the current frontier

`control/current_state.json` (2026-07-17) and the August bridge package on `main`
set the authoritative ceiling:

```text
NATIVE_CATALYTIC_FIBER_PUSHFORWARD_NOT_ESTABLISHED
SMALL_WALL_NOT_CROSSED
P_EQUALS_NP_NOT_PROVEN
FINITE_QUERY_EQUIVALENCE_ACCEPTED
UNRESTRICTED_REPLAY_EXCLUSION_IMPOSSIBLE_FROM_FINITE_DATA
BOUNDED_REPLAY_CLASS_NOT_YET_FROZEN
```

This branch predates the bridge merge and does not contain
`jacobian_holonomy_small_wall_bridge_v1`. The ceiling above is therefore cited from
`main` and is not re-derived here.

The next authorized action named by the control plane is:

```text
REPAIR_AND_REAUDIT_CARRIER_TOMOGRAPHY_OR_DEFINE_RICHER_ACCESS_MODEL
```

Nothing in this directory contributes to that action. The first real item under it is
`BOUNDED_REPLAY_CLASS_NOT_YET_FROZEN`, which is a design task on the main line, not a
calibration task here.
