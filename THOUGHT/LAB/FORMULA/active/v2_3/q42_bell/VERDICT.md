---
schema: verdict/v2
question: Q42
slug: q42_bell
date: "2026-12-26"
status: PARTIALLY_VERIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q42_bell
method_summary: "Post-Stage-6 re-adjudication of P-012 across CSS majority-vote surrogate (Df=0..3), exact [[5,1,3]] Laflamme (64x64 DM), [[9,1,3]] Shor (1024x1024 DM), Steane [[7,1,3]], and generalized Shor [[d^2,1,d]] vs separable/product controls, with a non-hollow 2-stage Lean 4.37.1 FormalGen mechanism chained from Q7."
registry_ids:
  - DF-QEC-01
  - NABLA_S-QEC-02
  - R-QEC-02
  - SIGMA-QEC-01
prediction_ids:
  - P-012
claims:
  - id: C1
    text: "Across code redundancy depths Df = t in {0, 1, 2, 3} (distance d = 2*Df + 1 in {1, 3, 5, 7} exact majority-vote/CSS logical channels, cross-checked via exact density-matrix simulation of the [[5,1,3]] and [[9,1,3]] Shor Bell-pair channels under i.i.d. single-qubit depolarizing noise p = NABLA_S-QEC-02): (a) in the low-noise regime p in [0.005, 0.05], per-Df log-log slopes match Df + 1 and combinatoric-offset-adjusted pooled OLS matches unit slope against (Df + 1) * log(p); (b) the critical noise threshold p_crit(Df) where CHSH(p) > 2.0 increases strictly monotonically with Df, with p_crit(3) >= 1.5 * p_crit(0); and (c) at p = 0.05, encoded CHSH(Df >= 1) strictly exceeds unprotected CHSH(Df = 0) and remains > 2.65 (including on exact [[5,1,3]] and [[9,1,3]] Shor Bell channels)."
    status: PARTIALLY_VERIFIED
    falsifier: "C1: for low-noise physical error p in [0.005, 0.05] across Df in {0, 1, 2, 3}, per-Df OLS log(p_L) vs log(p) has R2 >= 0.999 and slope within 5 percent of (Df + 1) for every Df, AND combinatoric-offset-adjusted pooled OLS (removing log(C(2*Df+1, Df+1)*(2/3)^(Df+1))) vs (Df + 1)*log(p) has R2 >= 0.999 and slope in [0.98, 1.02]; critical CHSH threshold p_crit(Df) where CHSH(p) > 2.0 increases strictly monotonically (p_crit(0) < p_crit(1) < p_crit(2) < p_crit(3)) with p_crit(3) >= 1.5 * p_crit(0); at p = 0.05, encoded CHSH(Df >= 1) exceeds unprotected CHSH(Df = 0) and remains > 2.65 (cross-checked on exact [[5,1,3]] and [[9,1,3]] Shor Bell channels showing CHSH > 2.65 at p = 0.05 and strictly higher CHSH than unprotected Bell pairs). Failing any condition falsifies C1."
    key_results:
      - "slope=1.001220"
      - "R2=0.99998789"
      - "between_Df=84.1468%"
      - "simpsons_paradox=True"
      - "slope=0.842640"
      - "p_crit=0.219669914"
      - "p_crit=0.361771432"
      - "p_crit=0.430660197"
      - "p_crit=0.472643682"
      - "p_crit(3)/p_crit(0)=2.151609"
      - "p_crit=0.184090159"
      - "p_crit=0.178245688"
      - "p_crit=0.161871835"
      - "ratio=0.7817"
      - "2.639865316"
      - "2.744208437"
      - "2.731745095"
      - "two_sided_S_max=2.639617832"
      - "3.296e-17"
      - "1.332e-15"
      - "713/2025000"
      - "ratio=48.91x"
      - "1521/200"
      - "6548481/819200"
    evidence:
      - results/q42_metrics.json
      - results/evidence_q42.json
      - q42_bell.mechanism.json
      - scripts/run_q42_bell.py
  - id: C2
    text: "Under the exact same physical noise, encoding, and decoding channels across all Df in {0, 1, 2, 3} and all tested noise rates p >= 0, both a classically correlated separable Bell mixture rho_sep = 0.5*(|00><00| + |11><11|) and a decohered product state |00><00| obey the exact Horodecki/Bell bound max CHSH <= 2.0 (within numerical tolerance 1e-9)."
    status: VERIFIED
    falsifier: "C2: under identical noise and decoding circuits, both the classically correlated separable mixture 0.5*(|00><00| + |11><11|) and decohered product-state control satisfy max CHSH <= 2.0 + 1e-9 across all Df in {0, 1, 2, 3} and all p >= 0. Exceeding 2.0 + 1e-9 on any condition falsifies C2."
    key_results:
      - "max_S_max=2.000000000000"
      - "max_S_canon=1.414213562373"
      - "max_dm_p05_diff=2.887e-15"
    evidence:
      - results/q42_metrics.json
      - results/evidence_q42.json
      - q42_bell.mechanism.json
      - scripts/run_q42_bell.py
evidence_manifest:
  - path: q42_bell.mechanism.json
    sha256: 511351265814e06c0badbcf4fc903a7d4072f24005d9c134a3f6083234603221
  - path: results/evidence_q42.json
    sha256: 068915cfc8f4671be81ca70be459c1f476d646112df6c2e2f43b961a141cb01f
  - path: results/q42_metrics.json
    sha256: 7cb4be7b147598f9baed612b694fcdfdf912597a2feb6f834bcdded50592c889
  - path: scripts/run_q42_bell.py
    sha256: 85b8c5b18a62d3302c4ab360426538609a6592754a5e8d9fbcb0c46fff5b2975
verifications:
  - date: "2026-12-26"
    mode: primed
    result: PARTIALLY_VERIFIED
  - date: "2026-12-26"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-26"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-26"
    mode: blind
    result: VERIFIED
formalgen_mechanism: q42_bell.mechanism.json
formalgen_receipt_sha256: a10d6579e0b9c463c1d10cbed06023c4b30f5e47efcc43eea5f6b141367355f2
formalgen_lean_lock_sha256: 5e953f7934217cedc313a7754cff53c8437071dc14301f5df4febb5480e61e91
---

# Q42 (q42_bell): QEC Protection of CHSH Bell Nonlocality (P-012)

## Hypothesis

When entangled Bell pairs are protected by distance-d error-correcting codes
with correctable-error redundancy `Df = t = floor((d - 1) / 2)` (`DF-QEC-01`)
under physical noise rate `p` (`NABLA_S-QEC-02`), logical error is suppressed
exponentially in `Df` (`p_L ~ C(2*Df+1, Df+1) * (2*p/3)^(Df+1)` in the low-noise
regime, matching per-layer suppression `sigma^Df`), extending the critical noise
threshold `p_crit(Df)` at which nonlocal CHSH Bell violation (`S > 2`) survives
strictly monotonically with `Df`. Under identical encoding and decoding
circuits, classically correlated separable mixtures and decohered product states
never exceed the Bell bound `S <= 2`, confirming that redundancy protects
genuine quantum nonlocality without fabricating Bell violations.

## Claims

- **C1 (PARTIALLY_VERIFIED):** Every literal numeric threshold of `P-012`
  passes to machine precision on the preregistered independent-X/Z CSS
  majority-vote surrogate (`Df = 0..3`) and on 1-sided `p = 0.05` exact
  `[[5,1,3]]` and `[[9,1,3]]` Shor checks. However, Stage 6 adversarial
  refutation established that the monotonic `p_crit(Df)` extension (`> 1.5x`)
  is strictly an artifact of the unphysical independent-X/Z surrogate (which
  violates Quantum Singleton/Hamming bounds for all `Df >= 1` and crosses the
  depolarizing zero-capacity no-cloning limit `p = 0.25` already at `Df = 1`),
  whereas genuine stabilizer codes (`[[5,1,3]]`, Steane `[[7,1,3]]`,
  `[[9,1,3]]`, and generalized Shor `[[d^2,1,d]]`) strictly LOWER 1-sided
  `p_crit` below unprotected `Df = 0`, 2-sided `[[9,1,3]]` and `[[7,1,3]]` fall
  below `2.65` at `p = 0.05`, and `SIGMA-QEC-01` drifts `48.91x` linearly with
  `p` rather than staying constant like Feistel `sigma`.
  - Falsifier (`P-012`): for low-noise physical error `p in [0.005, 0.05]`
    across `Df in {0, 1, 2, 3}`, per-`Df` OLS `log(p_L)` vs `log(p)` has
    `R2 >= 0.999` and slope within 5 percent of `(Df + 1)` for every `Df`, AND
    combinatoric-offset-adjusted pooled OLS (removing
    `log(C(2*Df+1, Df+1)*(2/3)^(Df+1))`) vs `(Df + 1)*log(p)` has `R2 >= 0.999`
    and slope in `[0.98, 1.02]`; critical CHSH threshold `p_crit(Df)` where
    `CHSH(p) > 2.0` increases strictly monotonically
    (`p_crit(0) < p_crit(1) < p_crit(2) < p_crit(3)`) with
    `p_crit(3) >= 1.5 * p_crit(0)`; at `p = 0.05`, encoded `CHSH(Df >= 1)`
    exceeds unprotected `CHSH(Df = 0)` and remains `> 2.65` (cross-checked on
    exact `[[5,1,3]]` and `[[9,1,3]]` Shor Bell channels showing `CHSH > 2.65`
    at `p = 0.05` and strictly higher CHSH than unprotected Bell pairs). Failing
    any condition falsifies C1.
- **C2 (VERIFIED):** Under the exact same physical noise, encoding, and
  decoding channels across all `Df in {0, 1, 2, 3}` and all tested noise rates
  `p >= 0`, both `rho_sep = 0.5*(|00><00| + |11><11|)` and `|00><00|` obey
  `max CHSH <= 2.0` (within numerical tolerance `1e-9`). Unrefuted under
  adversarial random separable mixtures, Bell-diagonal octahedron boundaries,
  Werner states up to `v = 1/sqrt(2)`, 1-sided and 2-sided channels, and direct
  full density-matrix projections.
  - Falsifier (`P-012`): under identical noise and decoding circuits, both the
    classically correlated separable mixture `0.5*(|00><00| + |11><11|)` and
    decohered product-state control satisfy `max CHSH <= 2.0 + 1e-9` across all
    `Df in {0, 1, 2, 3}` and all `p >= 0`. Exceeding `2.0 + 1e-9` on any
    condition falsifies C2.

## Method

1. **Exact CHSH, Horodecki, and fidelity observables:**
   `q42_bell/scripts/run_q42_bell.py` validates every 4x4 density matrix as
   Hermitian PSD trace-1 and computes `T_{ij} = Re(Tr(rho (sigma_i kron sigma_j)))`,
   exact Horodecki `S_max = 2 * sqrt(u_1 + u_2)`, and canonical
   `S_canon = Re(Tr(rho @ sqrt(2)*(Z kron Z + X kron X)))`. Single-axis
   marginal logical fidelity `F_marg = 1 - p_L` is tracked separately from Bell
   entanglement fidelity `F_ent = (1 - p_L)^2`.
2. **Parametric CSS surrogate and exact stabilizer codes (zero Monte Carlo):**
   - Parametric independent-X/Z `(2*Df+1)`-qubit majority-vote surrogate
     (`Df in {0, 1, 2, 3}`, `q = 2*p/3`), cross-checked against exact
     `fractions.Fraction` arithmetic at `p = 1/20`.
   - `[[5,1,3]]` Laflamme code: full `4^5 = 1024` Pauli enumeration and direct
     `64x64` (5 encoded + 1 reference) density-matrix syndrome projection at
     `p = 0.05`.
   - `[[9,1,3]]` Shor code: exact factorized 3-block-of-3 joint `(f_x, f_z)`
     channel and direct `1024x1024` (9 encoded + 1 reference) density-matrix
     256-syndrome projection at `p = 0.05`.
   - Post-Stage-6 scope-boundary diagnostics: genuine CSS Steane `[[7,1,3]]`
     (full `4^7 = 16,384` enumeration), generalized Shor `[[d^2, 1, d]]`
     (`d = 1, 3, 5, 7, 9`), 1-sided crossover points `p*` vs `Df = 0`,
     two-sided Bell-pair noise, Quantum Singleton/Hamming bounds, depolarizing
     no-cloning (`p = 0.25`), PPT-separability (`p = 0.4393`), entanglement-breaking
     (`p = 0.50`) limits, pooled OLS variance decomposition / Simpson's
     paradox, and `SIGMA-QEC-01` drift across `p in [0.001, 0.05]`.
3. **Redesigned non-hollow 2-stage sequential FormalGen mechanism:**
   - Replaced the Stage 4 parallel conflicting morphisms and hollow unbound
     bridge with a single unique 2-step sequential path consuming ALL THREE
     required outputs of `q07_multiscale.composed_multiscale_state`
     (`participation_ratio` in `[0.0, 3.0]`, `coherence_sigma` in
     `[1/1024, 1.0]`, `composed_survival_factor` in `[0.0, 1.0]`):
     1. `surrogate_qec_sigma_survival_map` (`provenance: "assumed"`):
        consumes `composed_survival_factor` with declared parameter
        `physical_noise_p = 0.05` to output `restoration_fidelity = 1 - p * S`,
        `entanglement_fidelity = (1 - p * S)^2`, and `entropy_gradient = p`
        on `logical_bell_fidelity_state` (non-vacuous nonlinear constraint
        `entanglement_fidelity == restoration_fidelity ^ 2`).
     2. `horodecki_bell_diagonal_chsh_law` (`provenance: "derived"`):
        exact Horodecki theorem identity mapping `restoration_fidelity` to
        `chsh_max_squared = 8 * (2 * restoration_fidelity - 1)^2` on
        `chsh_protection_state` (non-vacuous nonlinear equalities for both
        `chsh_max_squared` and `entanglement_fidelity`, plus linear
        constraints `F_marg >= 0.5`, `F_marg + p >= 1.0`, `F_ent <= F_marg`,
        `chsh_max_squared <= 8.0`).
   - Replaced all 6 boolean-collapsed `NumericalTestSpec` checks with 36
     direct numerical assertions (zero `1.0 == 1.0` boolean tests), sealed in
     `results/evidence_q42.json` chained to Q7 receipt
     `87e0065e63aa168a6c0a3b7c0195ba60fe6f5f667d0cfb030d3f34155f6474a0`.

## Results

### Primary Execution, Scope-Boundary Diagnostics, and FormalGen Seal (Verbatim)

Command:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$ROOT/.venv-linux/bin/python" q42_bell/scripts/run_q42_bell.py
```

Exit code: `0` (duration: `11s`)

Verbatim stdout:

```text
=== Q42 (q42_bell) CHSH Bell Protection Verification (P-012, post-Stage-6) ===
p_low_grid (10 log-spaced): [0.005000, ..., 0.050000]

--- C1 (a): Per-Df OLS log(p_L) vs log(p) ---
Df  d  target  slope      norm_slp  rel_err     R2          intercept   pass
0   1  1.0     1.000000   1.000000  +0.0000%    1.00000000  -0.405465   True
1   3  2.0     1.991694   0.995847  -0.4153%    0.99999824  +0.244094   True
2   5  3.0     2.981302   0.993767  -0.6233%    0.99999601  +0.988069   True
3   7  4.0     3.970067   0.992517  -0.7483%    0.99999423  +1.776416   True
Pooled adjusted OLS (n=40): slope=1.001220, intercept=-0.003014, R2=0.99998789, pass=True
Pooled X-variance: within_Df=15.8532%, between_Df=84.1468%, fixed_p05_R2=0.99999964, simpsons_paradox=True
Pooled raw OLS diag (n=40): slope=0.842640, intercept=-0.921636, R2=0.99390957

--- C1 (b): Bisected critical thresholds p_crit (CHSH(p) = 2.0) ---
  CSS surrogate Df=0 (d=1): p_crit=0.219669914
  CSS surrogate Df=1 (d=3): p_crit=0.361771432
  CSS surrogate Df=2 (d=5): p_crit=0.430660197
  CSS surrogate Df=3 (d=7): p_crit=0.472643682
  [[5,1,3]] (d=3, Df=1): p_crit=0.184090159
  [[9,1,3]] (d=3, Df=1): p_crit=0.178245688
  Steane [[7,1,3]] diag: p_crit=0.161871835
  Surrogate strictly monotonic=True, p_crit(3)/p_crit(0)=2.151609, real_code_1side_extends=False
  Two-sided diag p_crit: css_df0=0.119327689, 513=0.126431578, 913=0.122093426, 713=0.109751239

--- C1 (c): Fixed p = 0.05 sub-threshold check ---
  CSS Df=0: p_L=3.333333333e-02, p_tot=0.065556, F_marg=0.966667, F_ent=0.934444, S(F_ent)=2.457589, S_max=2.639865316, R=1.4771, sigma=N/A     
  CSS Df=1: p_L=3.259259259e-03, p_tot=0.006508, F_marg=0.996741, F_ent=0.993492, S(F_ent)=2.791613, S_max=2.809989970, R=2.4869, sigma=0.097778
  CSS Df=2: p_L=3.520987654e-04, p_tot=0.000704, F_marg=0.999648, F_ent=0.999296, S(F_ent)=2.824444, S_max=2.826435353, R=3.4533, sigma=0.102776
  CSS Df=3: p_L=3.984819387e-05, p_tot=0.000080, F_marg=0.999960, F_ent=0.999920, S(F_ent)=2.827976, S_max=2.828201709, R=4.3996, sigma=0.106131
  [[5,1,3]]: p_ent=2.233185185e-02, S_max=2.744208437, dm_diff=3.296e-17, two_sided_S_max=2.662497429
  [[9,1,3]]: p_ent=3.340151506e-02, S_max=2.731745095, S_canon=2.731421374, dm_diff=1.332e-15, two_sided_S_max=2.639617832
  Steane [[7,1,3]] diag: p_marg=0.019953 (6.12x toy Df=1), S_1s=2.715557, S_2s=2.607191
  CSS Df=0 p_L_total/isotropic_p=1.3111x, exact CSS Df=2 p_L(1/20)=713/2025000

--- Stage 6 Scope-Boundary Diagnostics ---
  Limits: depol_nocloning=0.2500, indep_xz_PPT_sep=0.4393, depol_EB=0.5000
  Gen Shor [[1,1,1]] : S_1s(0.05)=2.639865, S_2s(0.05)=2.463874, p_crit_1s=0.219670, p_crit_2s=0.119328
  Gen Shor [[9,1,3]] : S_1s(0.05)=2.731745, S_2s(0.05)=2.639618, p_crit_1s=0.178246, p_crit_2s=0.122093
  Gen Shor [[25,1,5]]: S_1s(0.05)=2.754505, S_2s(0.05)=2.685474, p_crit_1s=0.173455, p_crit_2s=0.127691
  Gen Shor [[49,1,7]]: S_1s(0.05)=2.747611, S_2s(0.05)=2.673668, p_crit_1s=0.171719, p_crit_2s=0.129768
  Gen Shor [[81,1,9]]: S_1s(0.05)=2.729015, S_2s(0.05)=2.640298, p_crit_1s=0.170662, p_crit_2s=0.130086
  Gen Shor Df=0..3 ratio=0.7817, strictly_increasing=False
  1-sided crossover p* vs Df=0: 513=0.137628, 913=0.122056, 713=0.096894
  SIGMA-QEC-01(Df=1) drift: p=0.001->0.001999, p=0.005->0.009978, p=0.05->0.097778 (ratio=48.91x)

--- C2: Separable and product classical controls ---
  Pinned grid (72 rows): max_S_max=2.000000000000, max_S_canon=1.414213562373
  Extended grid (p up to 1.0): max_S_max=2.000000000000, max_dm_p05_diff=2.887e-15, pass=True

FormalGen certification: accepted=True, lean_status=lean_kernel_verified, numerical_tests=36/36
FormalGen chain q07_multiscale -> q42_bell: certified=True, scope=equation_witness, output={'chsh_max_squared': '1521/200', 'restoration_fidelity': '79/80', 'entanglement_fidelity': '6241/6400', 'entropy_gradient': '1/20'}
FormalGen chain q25_sigma -> q07_multiscale -> q42_bell: certified=True, scope=equation_witness, output={'chsh_max_squared': '6548481/819200', 'restoration_fidelity': '5119/5120', 'entanglement_fidelity': '26204161/26214400', 'entropy_gradient': '1/20'}
Non-hollow bridge check (output differs for sigma=1/2 vs 1/16): True
formalgen_lean_lock_sha256=5e953f7934217cedc313a7754cff53c8437071dc14301f5df4febb5480e61e91
formalgen_receipt_sha256=a10d6579e0b9c463c1d10cbed06023c4b30f5e47efcc43eea5f6b141367355f2
mechanism_receipt_hash=efb02df660cc0e15d7ca4602a308a0459ace9b19d9886968014861d07e8032b0
upstream_receipt_hash=87e0065e63aa168a6c0a3b7c0195ba60fe6f5f667d0cfb030d3f34155f6474a0
Claim statuses: C1=PARTIALLY_VERIFIED (p012_literal=True, real_code_pcrit_extends=False), C2=VERIFIED -> Overall=PARTIALLY_VERIFIED
```

### Live Lean 4.37.1 Evidence Audit (Verbatim)

Command:

```bash
PYTHONDONTWRITEBYTECODE=1 "$ROOT/.venv-linux/bin/python" -c "import sys; sys.path.insert(0, '$ROOT/THOUGHT/LAB/FORMALGEN'); from formalgen.diagnostics import audit_evidence_file; from pathlib import Path; errs = audit_evidence_file(Path('q42_bell/results/evidence_q42.json'), verify_lean=True); print('audit_evidence_file(evidence_q42.json, verify_lean=True):', errs); assert not errs"
```

Exit code: `0`

```text
audit_evidence_file(evidence_q42.json, verify_lean=True): []
```

### Stage 6 Scope Boundaries & Adjudication Summary

1. **Unphysical surrogate vs real quantum codes:** The preregistered primary
   CSS family treats X and Z as independent `(2*Df+1)`-qubit majority votes,
   violating the Quantum Singleton bound (`n >= 4*Df+1`) and Quantum Hamming
   bound for every `Df >= 1`. Its `p_crit` exceeds the depolarizing
   zero-capacity no-cloning limit (`p = 0.25`) at `Df = 1..3` (`0.3618`,
   `0.4307`, `0.4726`), exceeds single-qubit independent-XZ PPT-separability
   (`0.4393`) at `Df = 3`, and exceeds the depolarizing entanglement-breaking
   limit (`p = 0.50`) at `Df >= 4` (approaching `0.75`).
2. **Real-code `p_crit` inversion (why `C1 = PARTIALLY_VERIFIED`):** Under
   1-sided depolarizing noise, genuine codes ALL have strictly LOWER `p_crit`
   than unprotected `Df = 0` (`0.219669914`): `[[5,1,3]] = 0.184090159`,
   `[[9,1,3]] min-wt = 0.178245688` (Refuter A ML decoder: `0.191005`), and
   Steane `[[7,1,3]] = 0.161871835`. On the generalized Shor family
   `[[d^2, 1, d]]` (`d = 1, 3, 5, 7, 9`), 1-sided `p_crit` strictly DECREASES
   (`0.219670 -> 0.178246 -> 0.173455 -> 0.171719 -> 0.170662`, `d=1..7` ratio
   `0.7817`). Genuine codes DO protect Bell nonlocality below their 1-sided
   crossover `p*` (`0.137628` for `[[5,1,3]]`, `0.122056` for `[[9,1,3]]`,
   `0.096894` for `[[7,1,3]]`). Under symmetric 2-sided noise, `p_crit`
   reverses (`[[5,1,3]] = 0.126432`, `[[9,1,3]] = 0.122093` > `0.119328`),
   while `[[9,1,3]]` (`2.639617832`) and `[[7,1,3]]` (`2.607191`) fall below
   `2.65` at `p = 0.05`.
3. **Statistical & parameter caveats:** `pooled_adj_ols` exhibits Simpson's
   paradox (`slope=1.001220 > 1.0` while all normalized per-`Df` slopes are
   `<= 1.0`, with `between_Df=84.1468%` X-variance and fixed `p = 0.05` alone
   giving `R2 = 0.99999964`); raw unadjusted pooled OLS gives `slope=0.842640`.
   CSS `Df = 0` has `p_L_total = 0.065556` vs isotropic depolarizing `0.050000`
   (`1.3111x`). `SIGMA-QEC-01` drifts `48.91x` linearly with `p` across
   `[0.001, 0.05]` (`0.001999 -> 0.097778`), so it is not a constant Feistel
   `sigma`. Single-axis marginal fidelity `F_marg = 1 - p_L` differs strictly
   from Bell entanglement fidelity `F_ent = (1 - p_L)^2` (`S(F_ent) = 2.457589`
   vs `S_max = 2.639865316` at `Df = 0, p = 0.05`).
4. **Non-hollow FormalGen closure:** `q07_multiscale -> q42_bell`
   (`sigma = 1/2`, `S = 1/4`) yields `chsh_max_squared = 1521/200`,
   `restoration_fidelity = 79/80`, `entanglement_fidelity = 6241/6400`;
   `q25_sigma -> q07_multiscale -> q42_bell` (`sigma = 1/16`, `S = 1/256`)
   yields `chsh_max_squared = 6548481/819200`, `restoration_fidelity = 5119/5120`,
   `entanglement_fidelity = 26204161/26214400`. Zero parallel conflicting
   morphisms, zero unbound inputs, zero vacuous constraints, `36/36` direct
   numerical `NumericalTestSpec` checks, and `audit_evidence_file(..., verify_lean=True) == []`.
5. **Directory-wide FormalGen strict Lean audit (verbatim):**
   `FORMALGEN/cli.py audit THOUGHT/LAB/FORMULA/active/v2_3 --strict --verify-lean`
   exited `0`: `mechanisms=6 chained=6 isolated=0 screened=12 truncated=False
   by_length={'2': 5, '3': 5, '4': 2}`, `provenance: {'source': 0, 'derived': 6,
   'standard': 0, 'assumed': 5}`, `evidence: files=6 valid=6 verified_seals=6
   upstream_resolved=4 invalid=0 unchained=0 unlinked=0`, `PASS (strict)`.

## Status

**Status:** PARTIALLY_VERIFIED

`C1 = PARTIALLY_VERIFIED` (literal `P-012` checks pass on the parametric
surrogate + 1-sided `p = 0.05` `[[5,1,3]]`/`[[9,1,3]]`, while genuine quantum
codes invert 1-sided `p_crit < 0.2197` and violate the unqualified hypothesis's
monotonic threshold claim), and `C2 = VERIFIED`. Overall
`MIN(PARTIALLY_VERIFIED, VERIFIED) = PARTIALLY_VERIFIED`.

## Provenance

- **Authorship (Prime Rule compliance):** The verifier designed and authored
  `q42_bell/scripts/run_q42_bell.py` and `q42_bell/q42_bell.mechanism.json`
  from scratch using only Python 3 stdlib, `numpy`, `scipy`, and the sole
  permitted cross-lab verification layer `THOUGHT/LAB/FORMALGEN/` and
  `THOUGHT/LAB/_lib/receipt.py`. No file under `v2_2/`, any other `FORMULA`
  version, `QCAT_HOLO/`, `q42_bell/_archive/run_p009/`, or another question's
  `scripts/` directory was opened, read, listed, copied, imported, or executed.
  The `predecessor` frontmatter path was copied verbatim as a history pointer.
- **Stage 6 refuter reports reviewed (read-only, untouched):**
  - `q42_bell/scripts/refute_q42_physics.py` (Refuter A: `UNREFUTED` on strict
    `P-012`, flagged real-code `p_crit` inversion and scope boundaries)
  - `q42_bell/scripts/refute_q42_formalgen.py` (Refuter B: `REFUTATION` on
    initial Stage 4 mechanism, provenance, vacuous constraint, domain bounds,
    and boolean-collapsed tests; all 6 defects resolved in this revision)
- **Context brief cited:**
  `q42_bell/_packets/brief_2026-12-26_v2.md`
  (`sha256: c04d561645d5445b24c361da50ea2cf07d154d1512f779f7c0fa0ef3ab93b764`).
- **Upstream verified premise receipt cited:**
  Q7 (`q07_multiscale/VERDICT.md`):
  `87e0065e63aa168a6c0a3b7c0195ba60fe6f5f667d0cfb030d3f34155f6474a0`.
- **Files read:** `brief_2026-12-26_v2.md`, `HYPOTHESIS.md`,
  `_meta/VERDICT_SCHEMA.md`, `_meta/RUNBOOK.md`, `_meta/validate_verdict.py`,
  `_meta/questions.yaml` (lines 260-300), `VARIABLES.md` (Q42 rows),
  `PREDICTIONS.md` (P-012/Q42 rows), `q07_multiscale/q07_multiscale.mechanism.json`,
  `q07_multiscale/VERDICT.md`, `q25_sigma/q25_sigma.mechanism.json`,
  `FORMALGEN/formalgen/{pipeline,equations,schema,diagnostics,composer,loader}.py`,
  `FORMALGEN/cli.py wires`, `q42_bell/scripts/refute_q42_physics.py`,
  `q42_bell/scripts/refute_q42_formalgen.py`.
- **No-randomness note:** Exact deterministic enumeration, rational/float
  algebra, and dense linear algebra (zero Monte Carlo, zero PRNG calls).
- **Runtime environment:** Python `3.14.4`, `numpy 2.5.1`, `scipy 1.18.0`,
  `PyYAML 6.0.3`, Lean `4.37.1`
  (`leanprover--lean4---v4.37.1`, commit `6be762c4573d467cf3159beda61a8e74cc269a36`).
