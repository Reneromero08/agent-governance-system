---
schema: verdict/v2
question: Q36
slug: q36_bohm
date: "2026-12-26"
status: VERIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q36_bohm
method_summary: "Fresh exact complex128 verification of [[5,1,3]] and [[4,2,2]] stabilizer codes (all 3 k=1 subspaces, exhaustive sub-distance trace distance, I(R;S), state-independent Petz recovery, product controls), 20 Mezzadri Haar isometries at n=6,8 (Page scaling, conservation, Petz Barnum-Knill bound, GHZ-dephased controls), and Stage-6-remediated non-vacuous Lean 4.37.1 FormalGen mechanism chained to Q57."
registry_ids:
  - DF-QEC-01
  - DF-EMB-01
  - DF-EMB-02
prediction_ids:
  - P-010
claims:
  - id: C1
    text: "On the [[5,1,3]] five-qubit perfect quantum code (n=5, k=1, d=3, t=DF-QEC-01=1) and the [[4,2,2]] four-qubit quantum error-detecting code (n=4, k=2, d=2), every physical subset S with |S| < d has zero trace distance between distinct logical codewords and zero quantum mutual information I(R; S) with a maximally entangled reference register R, while every complementary subset S^c with |S^c| >= n-(d-1) recovers arbitrary Haar-random logical states with unit fidelity via an explicit isometric/Petz recovery map, cleanly separating from an unencoded product-state negative control."
    status: VERIFIED
    falsifier: "C1: on [[5,1,3]] (d=3, t=DF-QEC-01=1) and [[4,2,2]] (d=2), every physical subset S with |S| < d has max pairwise logical trace distance <= 1e-12 and logical mutual information I(R; S) <= 1e-12 bits, every complementary subset S^c with |S^c| >= n - (d - 1) recovers >= 20 Haar-random logical states with min fidelity >= 1 - 1e-12, while the unencoded product-state control leaks trace distance >= 0.99 and I(R; S_0) >= 0.99 bits to a single physical qubit. Failing any condition falsifies C1."
    key_results:
      - "xl_ket0_eq_ket1=0.000e+00"
      - "max_td=1.249e-16"
      - "max_I=8.882e-16"
      - "min_F=0.999999999999999"
      - "max_KL=7.850e-17"
      - "max_td=1.110e-16"
      - "max_I=0.000e+00"
      - "min_Fe=1.000000000000000"
      - "max_td=1.000000000000"
      - "I(R;S0)=2.000000000000"
      - "C1 passed=True"
    evidence:
      - q36_bohm.mechanism.json
      - results/evidence_q36.json
      - results/q36_metrics.json
      - scripts/run_q36_bohm.py
      - scripts/seal_q36_evidence.py
  - id: C2
    text: "For Haar-random isometric encoders V: C^2 -> (C^2)^n at n=6 and n=8 qubits (20 independent Haar seeds per n), encoding one half of a maximally entangled Bell pair with reference qubit R yields a Page-theorem implicate-to-explicate mutual-information transition across subsystem size |S| with exact complementary conservation I(R; S) + I(R; S^c) = 2.0 bits and strict separation from a classical GHZ-dephased copy control."
    status: VERIFIED
    falsifier: "C2: across 20 Haar-random isometric encoders (1 -> n qubits) at n=6 and n=8, mean logical mutual information matches Page-theorem scaling: for n=8 at |S|=1 (n/2-3) I(R; S) <= 0.05 bits and at |S|=7 (n/2+3) I(R; S) >= 1.95 bits (jump >= 1.90 bits); at 1-qubit offset (n=6: |S|=2 vs 4; n=8: |S|=3 vs 5), mean I(R; S) stays <= 0.32 bits below half and >= 1.68 bits above half (jump >= 1.36 bits) and agrees with the analytical Page curve 3/(4^(n/2-m+1)*ln 2) within 0.04 bits for all m < n/2; complementary conservation satisfies max |I(R; S) + I(R; S^c) - 2.0| <= 1e-12 bits, while the classical GHZ-dephased control leaks I(R; S) >= 0.99 bits to any single physical qubit. Failing any condition falsifies C2."
    key_results:
      - "n8(1->7)=0.014890->1.986856 (jump=1.971966)"
      - "n6(2->4)=0.251031->1.746208 (jump=1.495178)"
      - "n8(3->5)=0.275418->1.734472 (jump=1.459054)"
      - "max_page_err n6=0.019475, n8=0.004912"
      - "n8(1->7)=0.010980->1.988013 (jump=1.977033)"
      - "n6(2->4)=0.249474->1.745613 (jump=1.496139)"
      - "n8(3->5)=0.264298->1.735276 (jump=1.470979)"
      - "max_page_err n6=0.021031, n8=0.006208"
      - "max_cons_err=9.681e-14"
      - "max_cons_err=1.941e-13"
      - "min_I=1.000000000000"
      - "C2 passed=True"
    evidence:
      - q36_bohm.mechanism.json
      - results/evidence_q36.json
      - results/q36_metrics.json
      - scripts/run_q36_bohm.py
      - scripts/seal_q36_evidence.py
evidence_manifest:
  - path: q36_bohm.mechanism.json
    sha256: c45f59b15d3635d7596247c13779aae159cf23c1dbd64942e47d1241d5f5e96d
  - path: results/evidence_q36.json
    sha256: 47d890d98cd025ade92e6edb1fec70e128f03d46df908dddae45f7d42500b813
  - path: results/q36_metrics.json
    sha256: a735e094ce816fdf2207a282493a3f84995a60a0feb290ca057b43f0ebf0dd37
  - path: scripts/run_q36_bohm.py
    sha256: c5f1c09afe8428882e50ab28f57c155115eef665c2ea0cbc8ee435e6172cfb3c
  - path: scripts/seal_q36_evidence.py
    sha256: f8e98d1d79591522e13c52b4e480f6e4906d3d4383b181a7f495950a4a0bf184
verifications:
  - date: "2026-12-26"
    mode: primed
    result: VERIFIED
  - date: "2026-12-26"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-26"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-26"
    mode: blind
    result: VERIFIED
formalgen_mechanism: q36_bohm.mechanism.json
formalgen_receipt_sha256: 82cbb156a69c09789e18b137322982937d59028502ec79301142f61ef288c616
formalgen_lean_lock_sha256: a74e180e5f3f7dc796215f5caa3ef5d3159cc7cfc1abf1a376e07754f1833e3d
---

# Q36 (q36_bohm): Bohm Implicate/Explicate Enfolding Below Quantum Code Distance

## Hypothesis

In quantum error-correcting stabilizer codes and Haar-random holographic
isometric encoders, logical information is enfolded nonlocally across physical
carriers in an implicate order: any physical subset S strictly smaller than the
code distance d reveals zero information about the encoded logical state
(indistinguishable reduced density matrices and zero quantum mutual information
with a purifying reference qubit R), whereas any complementary explicate subset
S^c of size at least n - (d - 1) permits exact decoding of arbitrary logical
superpositions. On continuous Haar-random isometric encoders, logical mutual
information follows the Page-theorem transition across subsystem size |S| (near
zero far below half, jumping sharply across half to near-complete 2.0 bits
with exact complementary conservation), cleanly separating from unencoded
product states and classical-copy (dephased GHZ) controls.

## Claims

- **C1 (VERIFIED):** On the [[5,1,3]] five-qubit perfect quantum code (n=5,
  k=1, d=3, t=DF-QEC-01=1) and the [[4,2,2]] four-qubit quantum error-detecting
  code (n=4, k=2, d=2), every physical subset S with |S| < d has zero trace
  distance between distinct logical codewords and zero quantum mutual
  information I(R; S) with a maximally entangled reference register R, while
  every complementary subset S^c with |S^c| >= n-(d-1) recovers arbitrary
  Haar-random logical states with unit fidelity via an explicit isometric/Petz
  recovery map, cleanly separating from an unencoded product-state negative
  control.
  - Falsifier (`P-010`): C1: on [[5,1,3]] (d=3, t=DF-QEC-01=1) and [[4,2,2]]
    (d=2), every physical subset S with |S| < d has max pairwise logical trace
    distance <= 1e-12 and logical mutual information I(R; S) <= 1e-12 bits,
    every complementary subset S^c with |S^c| >= n - (d - 1) recovers >= 20
    Haar-random logical states with min fidelity >= 1 - 1e-12, while the
    unencoded product-state control leaks trace distance >= 0.99 and I(R; S_0)
    >= 0.99 bits to a single physical qubit. Failing any condition falsifies C1.
- **C2 (VERIFIED):** For Haar-random isometric encoders V: C^2 -> (C^2)^n at
  n=6 and n=8 qubits (20 independent Haar seeds per n), encoding one half of a
  maximally entangled Bell pair with reference qubit R yields a Page-theorem
  implicate-to-explicate mutual-information transition across subsystem size
  |S| with exact complementary conservation I(R; S) + I(R; S^c) = 2.0 bits and
  strict separation from a classical GHZ-dephased copy control.
  - Falsifier (`P-010`): C2: across 20 Haar-random isometric encoders (1 -> n
    qubits) at n=6 and n=8, mean logical mutual information matches
    Page-theorem scaling: for n=8 at |S|=1 (n/2-3) I(R; S) <= 0.05 bits and at
    |S|=7 (n/2+3) I(R; S) >= 1.95 bits (jump >= 1.90 bits); at 1-qubit offset
    (n=6: |S|=2 vs 4; n=8: |S|=3 vs 5), mean I(R; S) stays <= 0.32 bits below
    half and >= 1.68 bits above half (jump >= 1.36 bits) and agrees with the
    analytical Page curve 3/(4^(n/2-m+1)*ln 2) within 0.04 bits for all m < n/2;
    complementary conservation satisfies max |I(R; S) + I(R; S^c) - 2.0| <=
    1e-12 bits, while the classical GHZ-dephased control leaks I(R; S) >= 0.99
    bits to any single physical qubit. Failing any condition falsifies C2.

## Method

1. **Exact complex128 stabilizer code construction:**
   - **[[5,1,3]] perfect code (n=5, k=1, d=3, t=DF-QEC-01=1):** Built exact
     32x32 Kronecker Pauli matrices for `g1 = XZZXI`, `g2 = IXZZX`,
     `g3 = XIXZZ`, `g4 = ZXIXZ`, `Z_L = ZZZZZ`, `X_L = XXXXX`. Constructed
     `|0_L>` as the unique +1 joint eigenstate of `{g1, g2, g3, g4, Z_L}`, set
     `|1_L> = X_L |0_L>`, and verified commutation/anticommutation, projector
     trace `2`, phase agreement with `{g1, g2, g3, g4, -Z_L}`, orthogonality,
     and `||X_L |0_L> - |1_L>|| = 0.0 <= 1e-14`.
   - **[[4,2,2]] error-detecting code (n=4, k=2, d=2, t=DF-QEC-01=0 for
     unlocated errors; 1 located erasure recoverable):** Built exact 16x16
     Pauli matrices for `g1 = XXXX`, `g2 = ZZZZ`, `Z_L1 = ZZII`, `Z_L2 = ZIZI`,
     `X_L1 = XIXI`, `X_L2 = XXII`. Extracted `|00_L>` as the unique +1 joint
     eigenstate of `{g1, g2, Z_L1, Z_L2}` and generated `|01_L> = X_L2 |00_L>`,
     `|10_L> = X_L1 |00_L>`, `|11_L> = X_L1 X_L2 |00_L>`. Verified projector
     trace `4`, mutual orthonormality, and exact joint eigenvalues for all 4
     basis states.
2. **C1 exhaustive sub-distance diagnostics, Petz recovery, and controls:**
   - Enumerated all `C(5,1)=5` and `C(5,2)=10` subsets (`|S| < 3`) for
     `[[5,1,3]]` and all `C(4,1)=4` subsets (`|S| < 2`) for `[[4,2,2]]` (full
     `k=2` with 8 probe states plus all three computational `k=1` subspaces:
     `{|00_L>, |11_L>}`, `{|00_L>, |10_L>}`, and `{|00_L>, |01_L>}`, the last
     added during Stage 6 remediation using an independent spawned seed
     `SeedSequence([20261226, 42201])` so original `spawn(8)` draws remain
     unchanged).
   - Computed exact pairwise trace distance `0.5 * sum |eigvalsh(rho_a - rho_b)|`
     and exact quantum mutual information `I(R; S) = S(R) + S(S) - S(RS)` in
     bits via `eigvalsh` of Hermitianized reduced density matrices, cross-checked
     against Schmidt SVD entropies.
   - Constructed the explicit state-independent Petz recovery CPTP channel
     `K_alpha = sigma_L^(1/2) A_alpha^dagger E(sigma_L)^(-1/2)` (reference
     `sigma_L = I_{d_L}/d_L`, orthogonal-complement Kraus completion on
     `ker(E(sigma_L))`) for every complement `S^c` with `|S^c| >= n - (d - 1)`
     (all 16 subsets for `[[5,1,3]]`, all 5 subsets for `[[4,2,2]]`). Audited
     Knill-Laflamme Frobenius residual, trace-preserving completeness,
     entanglement fidelity on `(I_R tensor R)(|Psi_{RS^c}>)`, and pure-state
     recovery fidelity across 25 Haar-random logical states per complement.
   - Evaluated the unencoded product-state control `|psi> tensor |0>^(n-1)` on
     `S_0 = {0}` at `n=5` and `n=4`, and reported `DF-EMB-01` and `DF-EMB-02`.
3. **C2 exact Mezzadri Haar isometric encoders and controls:**
   - Using `np.random.SeedSequence(20261226).spawn(8)`, drew 20 Mezzadri
     Haar-random isometries `V: C^2 -> C^(2^n)` via complex Ginibre QR with
     positive-diagonal R phase correction at `n=6` (`dim=64`) and `n=8`
     (`dim=256`).
   - For every `m = 1 .. n - 1`, computed `I(R; S)`, `I(R; S^c)`, `S(R|S^c)`,
     and `DF-EMB-01(rho_S)` on both contiguous (`{0..m-1}`) and uniformly random
     `m`-qubit subsets. Compared every `m < n/2` mean against three clearly
     separated references:
     1. Preregistered P-010 analytical formula
        `page_analytical_bits = 3 / (4^(n/2 - m + 1) * ln 2)` (tested verbatim
        against `<= 0.04` bits).
     2. Fixed exact unconstrained Haar pure-state Page formula
        `page_exact_pure_bits = E_Page[S(R)] + E_Page[S(S)] - E_Page[S(RS)]`
        (fixing the Stage-6-identified `S(R) = 1.0` mixup in the initial draft).
     3. Leading-order Haar-isometry (`rho_R = I_2/2`) expectation
        `page_isometric_leading_bits = 3 * (4^m - 1) / (4 * 2^n * ln 2)`.
   - Measured actual Petz entanglement fidelity `F_e` on contiguous `m < n/2`
     for all 20 draws at `n=6` and `n=8`, checking both the proved Barnum-Knill
     lower bound `F_e >= 1 - 1.5 * I(R; S)` and the assumed mean-leakage
     surrogate `mean I(R; S) <= 3 * (m / n)^2`.
   - Built the full `(n+1)`-qubit classical GHZ-dephased control
     `rho_cl = 0.5 |0><0|_R x |0...0><0...0| + 0.5 |1><1|_R x |1...1><1...1|`
     and measured `I(R; S)`, `I(R; S^c)`, and `S(R|S^c)` on every single-qubit
     subset `|S| = 1` at `n=6` and `n=8`.
4. **Stage-6-remediated FormalGen mechanism, Lean 4.37.1 seal, and chains:**
   - Redesigned `q36_bohm.mechanism.json` to be non-vacuous, input-dependent,
     domain-consistent, and semantically clean across the entire declared box:
     - Entry `holographic_enfolding_input`: `boundary_entropy_bits in [0.0, 8.0]`
       and `global_entropy_bits in [4.0, 128.0]` with `boundary_entropy_bits <=
       0.40 * global_entropy_bits`, strictly containing Q57's exit
       `[1.0, 4.0] x [32.0, 128.0]`, all C1 codes (`[[4,2,2]]` `0.25`,
       `[[5,1,3]]` `0.20` and `0.40`), and all sub-half C2 Haar states
       (`n=6`: `0.167, 0.333`; `n=8`: `0.125, 0.250, 0.375`).
     - Intermediate `implicate_code_distance_state`: renamed wire label to
       `logical_mutual_info_bits` (eliminating conflation with
       `boundary_entropy_bits`), `logical_leakage_bits in [0.0, 0.48]` bits,
       and `logical_entropy_bits in [1.0, 1.0]` bits (matching morphism 1
       exactly with zero box-vs-output contradiction).
     - Morphism 1 `holographic_cut_to_subdistance_code` (`provenance="assumed"`):
       input-dependent rational mean-leakage upper-envelope surrogate
       `out.logical_leakage_bits = 3 * (in.boundary_entropy_bits /
       in.global_entropy_bits) ** 2; out.logical_entropy_bits = 1`, with guards
       covering the entire entry domain (`b >= 0`, `g >= 4`, `b <= 0.4 * g`).
       A bogus `(0, 4)` stub yields `(0, -1, 1)` whereas Q57 `(1, 32)` yields
       `(3/1024, -1021/1024, 2039/2048)` and Q36 witness `(1, 8)` yields
       `(3/64, -61/64, 119/128)`.
     - Morphism 2 `complement_recovery_and_purity_bound`
       (`provenance="derived"`): exact across the entire intermediate domain
       `[0.0, 0.48] x [1.0, 1.0]` with guards matching the full box:
       `out.conditional_entropy_bits = in.logical_leakage_bits -
       in.logical_entropy_bits` (exact Schmidt purity identity `S(R|S^c) =
       I(R; S) - S(R)`) and `out.restoration_fidelity = 1 - (3 / 2) *
       in.logical_leakage_bits` (proved lower bound on entanglement fidelity
       `F_e(R_Petz)` via `D_1 >= D_{1/2}`, Uhlmann's theorem, Barnum-Knill
       (2002) Theorem 2 `F_e(R_Petz) >= F_e(R_opt)^2 >= 2^(-2*I(R; S))`, and
       `exp(-x) >= 1 - x` since `2 ln 2 < 1.5`; tight equality `1.0` at
       `I(R; S) == 0`).
     - Exit `implicate_explicate_recovery_state`: `restoration_fidelity in
       [0.28, 1.0]` (subset `[0.0, 1.0]`, explicitly documented as the proved
       Petz `F_e` lower bound), `conditional_entropy_bits in [-1.0, -0.52]`
       (subset `[-4.0, 4.0]`), and exact coupling constraint
       `restoration_fidelity + 1.5 * conditional_entropy_bits == -0.5`.
   - Sealed `results/evidence_q36.json` via `certify_mechanism_with_evidence(...)`
     chained to Q57's verified receipt hash with 56 fail-closed
     `NumericalTestSpec` checks (adding `DF-QEC-01`, `[[5,1,3]]` KL/TP/conservation,
     `[[4,2,2]] k=1 {|00>, |01>}`, Petz Barnum-Knill slack, and assumed
     mean-envelope checks), audited with `verify_lean=True` under Lean `4.37.1`.
   - Chain distinction (honest): because `q57`'s `evidence_q57.json` chains
     `upstream_receipt_hash` directly to `q25` (`6d6e99ad...`, bypassing `q07`),
     the cryptographic receipt chain is **`q25_sigma -> q57_mera_holography ->
     q36_bohm`**, while the FormalGen typed structural diagram chain is
     **`q25_sigma -> q07_multiscale -> q57_mera_holography -> q36_bohm`**.

## Results

### Primary Execution (Verbatim)

Command (run from repo root):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/scripts/run_q36_bohm.py
```

Exit code: `0`

Verbatim stdout:

```text
=== Q36 (q36_bohm, P-010) Exact complex128 Verification ===
master_seed=20261226, dtype=complex128, n_haar_states=25, n_haar_isometries=20

--- C1: Stabilizer Code Algebra ---
[[5,1,3]] (t=DF-QEC-01=1): max_comm=0.000e+00, xl_zl_anticomm=0.000e+00, xl_ket0_eq_ket1=0.000e+00, tr_P=2.000000000000, proj_err=2.655e-16
[[4,2,2]] (t=DF-QEC-01=0, d=2): max_comm=0.000e+00, max_anticomm=0.000e+00, max_res=0.000e+00, ortho_err=4.441e-16, tr_P=4.000000000000, proj_err=4.441e-16

--- C1: Exhaustive Sub-Distance & Petz Complementary Recovery ---
[[5,1,3]]           : sub_sets=15, max_td=1.249e-16, max_I=8.882e-16, cons_err=1.066e-14, sc_sets=16, min_F=0.999999999999999, min_Fe=0.999999999999999, max_KL=7.850e-17, max_TP=6.193e-15, svd_diff=8.882e-16
  DF-EMB-02: probes=1.175510 (cpx=2.133333/real=1.814815), haar=1.890897 (cpx=3.334506/real=1.763451), basis=1.000000
[[4,2,2]]_k2        : sub_sets= 4, max_td=1.110e-16, max_I=0.000e+00, cons_err=8.882e-16, sc_sets= 5, min_F=0.999999999999999, min_Fe=1.000000000000000, max_KL=0.000e+00, max_TP=1.155e-15, svd_diff=0.000e+00
  DF-EMB-02: probes=1.183673 (cpx=4.000000/real=3.379310), haar=1.798496 (cpx=6.097706/real=3.390448), basis=1.000000
[[4,2,2]]_k1_00_11  : sub_sets= 4, max_td=1.110e-16, max_I=0.000e+00, cons_err=0.000e+00, sc_sets= 5, min_F=0.999999999999999, min_Fe=0.999999999999999, max_KL=0.000e+00, max_TP=7.022e-16, svd_diff=2.220e-16
  DF-EMB-02: probes=1.175510 (cpx=2.133333/real=1.814815), haar=1.804400 (cpx=3.509877/real=1.945177), basis=1.000000
[[4,2,2]]_k1_00_10  : sub_sets= 4, max_td=1.110e-16, max_I=0.000e+00, cons_err=0.000e+00, sc_sets= 5, min_F=0.999999999999999, min_Fe=0.999999999999999, max_KL=0.000e+00, max_TP=7.022e-16, svd_diff=2.220e-16
  DF-EMB-02: probes=1.175510 (cpx=2.133333/real=1.814815), haar=1.854396 (cpx=3.667503/real=1.977734), basis=1.000000
[[4,2,2]]_k1_00_01  : sub_sets= 4, max_td=1.110e-16, max_I=0.000e+00, cons_err=0.000e+00, sc_sets= 5, min_F=0.999999999999999, min_Fe=0.999999999999999, max_KL=0.000e+00, max_TP=7.022e-16, svd_diff=2.220e-16
  DF-EMB-02: probes=1.175510 (cpx=2.133333/real=1.814815), haar=1.825266 (cpx=3.643667/real=1.996239), basis=1.000000
Unencoded product n=5 S0={0}: max_td=1.000000000000, I(R;S0)=2.000000000000, DF-EMB-01(pure)=1.000000, DF-EMB-01(bell)=2.000000
Unencoded product n=4 S0={0}: max_td=1.000000000000, I(R;S0)=2.000000000000, DF-EMB-01(pure)=1.000000, DF-EMB-01(bell)=2.000000
C1 passed=True

--- C2: Mezzadri Haar Isometric Enfolding & Page Scaling ---
n=6 (dim=64): max_iso_err=1.026e-15, max_cons_err=9.681e-14, max_svd_diff=9.637e-14, min_eig=-3.815e-16
  subset_kind=contiguous:
    m=1: mean=0.053136 std=0.024656 cons_err=9.148e-14 S(R|Sc)=-0.946864 DF01=1.9542 | page_asym=0.067626 err=0.014491 | page_iso=0.050720 err_iso=0.002416 | page_pure=0.050654 env=0.083333 | petz_Fe_mean=0.98156 min=0.96838 lb_slack=+0.01662
    m=2: mean=0.251031 std=0.031443 cons_err=1.377e-14 S(R|Sc)=-0.748969 DF01=3.5725 | page_asym=0.270505 err=0.019475 | page_iso=0.253599 err_iso=0.002568 | page_pure=0.253269 env=0.333333 | petz_Fe_mean=0.91028 min=0.89057 lb_slack=+0.23073
    m=3: mean=0.990745 std=0.060334 cons_err=1.377e-14 S(R|Sc)=-0.009255 DF01=5.3280
    m=4: mean=1.746208 std=0.043250 cons_err=1.554e-14 S(R|Sc)=0.746208 DF01=5.4978 | 2-page_asym=1.729495 | 2-page_iso=1.746401
    m=5: mean=1.954035 std=0.020606 cons_err=9.681e-14 S(R|Sc)=0.954035 DF01=3.6569 | 2-page_asym=1.932374 | 2-page_iso=1.949280
  subset_kind=random:
    m=1: mean=0.048195 std=0.021683 cons_err=9.526e-14 S(R|Sc)=-0.951805 DF01=1.9336 | page_asym=0.067626 err=0.019432 | page_iso=0.050720 err_iso=0.002525 | page_pure=0.050654 env=0.083333
    m=2: mean=0.249474 std=0.041459 cons_err=1.910e-14 S(R|Sc)=-0.750526 DF01=3.5583 | page_asym=0.270505 err=0.021031 | page_iso=0.253599 err_iso=0.004125 | page_pure=0.253269 env=0.333333
    m=3: mean=1.004184 std=0.041391 cons_err=1.288e-14 S(R|Sc)=0.004184 DF01=5.2943
    m=4: mean=1.745613 std=0.047454 cons_err=1.332e-14 S(R|Sc)=0.745613 DF01=5.4825 | 2-page_asym=1.729495 | 2-page_iso=1.746401
    m=5: mean=1.955902 std=0.016568 cons_err=9.193e-14 S(R|Sc)=0.955902 DF01=3.6909 | 2-page_asym=1.932374 | 2-page_iso=1.949280
n=8 (dim=256): max_iso_err=7.779e-16, max_cons_err=1.941e-13, max_svd_diff=1.579e-13, min_eig=-5.109e-16
  subset_kind=contiguous:
    m=1: mean=0.014890 std=0.008123 cons_err=1.941e-13 S(R|Sc)=-0.985110 DF01=1.9910 | page_asym=0.016907 err=0.002016 | page_iso=0.012680 err_iso=0.002211 | page_pure=0.012676 env=0.046875 | petz_Fe_mean=0.99484 min=0.98755 lb_slack=+0.00511
    m=2: mean=0.068525 std=0.009882 cons_err=6.484e-14 S(R|Sc)=-0.931475 DF01=3.8896 | page_asym=0.067626 err=0.000899 | page_iso=0.063400 err_iso=0.005125 | page_pure=0.063379 env=0.187500 | petz_Fe_mean=0.97605 min=0.96989 lb_slack=+0.05464
    m=3: mean=0.275418 std=0.021694 cons_err=4.174e-14 S(R|Sc)=-0.724582 DF01=7.1514 | page_asym=0.270505 err=0.004912 | page_iso=0.266279 err_iso=0.009139 | page_pure=0.266192 env=0.421875 | petz_Fe_mean=0.90053 min=0.88035 lb_slack=+0.27551
    m=4: mean=1.008989 std=0.024239 cons_err=1.688e-14 S(R|Sc)=0.008989 DF01=10.7665
    m=5: mean=1.734472 std=0.021922 cons_err=3.997e-14 S(R|Sc)=0.734472 DF01=10.7234 | 2-page_asym=1.729495 | 2-page_iso=1.733721
    m=6: mean=1.936417 std=0.015651 cons_err=5.973e-14 S(R|Sc)=0.936417 DF01=7.1549 | 2-page_asym=1.932374 | 2-page_iso=1.936600
    m=7: mean=1.986856 std=0.008940 cons_err=1.581e-13 S(R|Sc)=0.986856 DF01=3.9069 | 2-page_asym=1.983093 | 2-page_iso=1.987320
  subset_kind=random:
    m=1: mean=0.010980 std=0.004630 cons_err=1.521e-13 S(R|Sc)=-0.989020 DF01=1.9906 | page_asym=0.016907 err=0.005926 | page_iso=0.012680 err_iso=0.001700 | page_pure=0.012676 env=0.046875
    m=2: mean=0.062476 std=0.012049 cons_err=6.217e-14 S(R|Sc)=-0.937524 DF01=3.8999 | page_asym=0.067626 err=0.005150 | page_iso=0.063400 err_iso=0.000923 | page_pure=0.063379 env=0.187500
    m=3: mean=0.264298 std=0.023796 cons_err=4.130e-14 S(R|Sc)=-0.735702 DF01=7.1776 | page_asym=0.270505 err=0.006208 | page_iso=0.266279 err_iso=0.001981 | page_pure=0.266192 env=0.421875
    m=4: mean=0.993405 std=0.027741 cons_err=1.776e-14 S(R|Sc)=-0.006595 DF01=10.7350
    m=5: mean=1.735276 std=0.020868 cons_err=3.819e-14 S(R|Sc)=0.735276 DF01=10.8097 | 2-page_asym=1.729495 | 2-page_iso=1.733721
    m=6: mean=1.935900 std=0.016216 cons_err=6.306e-14 S(R|Sc)=0.935900 DF01=7.1671 | 2-page_asym=1.932374 | 2-page_iso=1.936600
    m=7: mean=1.988013 std=0.005829 cons_err=1.581e-13 S(R|Sc)=0.988013 DF01=3.9146 | 2-page_asym=1.983093 | 2-page_iso=1.987320
Jumps [contiguous]: n8(1->7)=0.014890->1.986856 (jump=1.971966); n6(2->4)=0.251031->1.746208 (jump=1.495178); n8(3->5)=0.275418->1.734472 (jump=1.459054); max_page_err n6=0.019475, n8=0.004912
Jumps [random]: n8(1->7)=0.010980->1.988013 (jump=1.977033); n6(2->4)=0.249474->1.745613 (jump=1.496139); n8(3->5)=0.264298->1.735276 (jump=1.470979); max_page_err n6=0.021031, n8=0.006208
GHZ-dephased n=6: min_I=1.000000000000, max_I=1.000000000000, S(R|Sc)=0.000000000000
GHZ-dephased n=8: min_I=1.000000000000, max_I=1.000000000000, S(R|Sc)=0.000000000000
C2 passed=True
Overall earned status: VERIFIED
Wrote /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/results/q36_metrics.json
```

### Determinism, FormalGen Sealing, and Non-Vacuity Check (Verbatim)

Command (run from repo root):

```bash
PY="/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/.venv-linux/bin/python" && V23="/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/THOUGHT/LAB/FORMULA/active/v2_3" && H1=$(sha256sum "$V23/q36_bohm/results/q36_metrics.json" | awk '{print $1}') && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$PY" "$V23/q36_bohm/scripts/run_q36_bohm.py" > /dev/null && H2=$(sha256sum "$V23/q36_bohm/results/q36_metrics.json" | awk '{print $1}') && echo "determinism: H1=$H1 H2=$H2 match=$(test "$H1" = "$H2" && echo YES || echo NO)" && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$PY" "$V23/q36_bohm/scripts/seal_q36_evidence.py"
```

Exit code: `0`

Verbatim stdout:

```text
determinism: H1=a735e094ce816fdf2207a282493a3f84995a60a0feb290ca057b43f0ebf0dd37 H2=a735e094ce816fdf2207a282493a3f84995a60a0feb290ca057b43f0ebf0dd37 match=YES
=== Q36 (q36_bohm) FormalGen Certification & Chain Check ===
lean_version=Lean (version 4.37.1, x86_64-unknown-linux-gnu, commit 6be762c4573d467cf3159beda61a8e74cc269a36, Release)
accepted=True, lean_status=lean_kernel_verified, numerical_tests=56/56
record_sha256=97dcb52bedb6cc22c25aa8a39481e4d4042632048b29bfd2cb5c51927fdab53f
upstream_receipt_hash=bdde0efb63ad9fe6346f4c572b28af1e08a890ba1db45d113a5d80e3a1a5957d
mechanism_receipt_hash=7271350c4afa81e65d2aeb6a8dc873bc74eb980349ddd7bba1b2cb55e8039623
formalgen_lean_lock_sha256=a74e180e5f3f7dc796215f5caa3ef5d3159cc7cfc1abf1a376e07754f1833e3d
formalgen_receipt_sha256=82cbb156a69c09789e18b137322982937d59028502ec79301142f61ef288c616
audit_evidence_file(verify_lean=True): errors=0
chain_2step (q57->q36): certified=True, scope=equation_witness, reason=None, computed_output={'conditional_entropy_bits': '-1021/1024', 'restoration_fidelity': '2039/2048'}
chain_4step_structural (q25->q07->q57->q36): certified=True, scope=equation_witness, reason=None, computed_output={'conditional_entropy_bits': '-1021/1024', 'restoration_fidelity': '2039/2048'}
non_vacuity_check bogus(0,4)->q36: output={'conditional_entropy_bits': '-1', 'restoration_fidelity': '1'}, distinct_from_q57=True
Wrote /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/results/evidence_q36.json
```

### FormalGen Full-Directory Strict Audit with Live Lean Verification (Verbatim)

Command (run from repo root):

```bash
PY="/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/.venv-linux/bin/python" && V23="THOUGHT/LAB/FORMULA/active/v2_3" && PYTHONDONTWRITEBYTECODE=1 "$PY" THOUGHT/LAB/FORMALGEN/cli.py check "$V23/q36_bohm/q36_bohm.mechanism.json" && PYTHONDONTWRITEBYTECODE=1 "$PY" THOUGHT/LAB/FORMALGEN/cli.py audit "$V23" --strict --verify-lean
```

Exit code: `0`

Verbatim stdout:

```text
[formalgen] file ok: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/q36_bohm.mechanism.json
[formalgen] record equations=1/1
[formalgen] PASS (lean=/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean)
[formalgen] audit directory: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/THOUGHT/LAB/FORMULA/active/v2_3
[formalgen] mechanisms=6 chained=6 isolated=0 screened=12 truncated=False by_length={'2': 5, '3': 5, '4': 2}
[formalgen] provenance: {'source': 0, 'derived': 6, 'standard': 0, 'assumed': 5}
[formalgen] evidence: files=6 valid=6 verified_seals=6 upstream_resolved=4 invalid=0 unchained=0 unlinked=0
[formalgen] screened chains in directory:
  chain[2]: q07_multiscale -> q42_bell
  chain[2]: q07_multiscale -> q57_mera_holography
  chain[3]: q07_multiscale -> q57_mera_holography -> q36_bohm
  chain[2]: q25_sigma -> q07_multiscale
  chain[3]: q25_sigma -> q07_multiscale -> q42_bell
  chain[3]: q25_sigma -> q07_multiscale -> q57_mera_holography
  chain[4]: q25_sigma -> q07_multiscale -> q57_mera_holography -> q36_bohm
  chain[2]: q34_platonic -> q07_multiscale
[formalgen] PASS (strict)
```

### Domain, Guard, and Non-Vacuity Verification Across All C1/C2/Q57 Points (Verbatim)

Command (run from repo root):

```bash
PY="/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/.venv-linux/bin/python" && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$PY" -c "<inline domain/guard/non-vacuity check>"
```

Exit code: `0`

Verbatim stdout:

```text
[[4,2,2]] m=1 : leak=3/16         cond=-13/16       fid_lb=23/32
[[5,1,3]] m=1 : leak=3/25         cond=-22/25       fid_lb=41/50
[[5,1,3]] m=2 : leak=12/25        cond=-13/25       fid_lb=7/25
Haar n=6 m=1  : leak=1/12         cond=-11/12       fid_lb=7/8
Haar n=6 m=2  : leak=1/3          cond=-2/3         fid_lb=1/2
Haar n=8 m=1  : leak=3/64         cond=-61/64       fid_lb=119/128
Haar n=8 m=2  : leak=3/16         cond=-13/16       fid_lb=23/32
Haar n=8 m=3  : leak=27/64        cond=-37/64       fid_lb=47/128
Q57 (1,32)    : leak=3/1024       cond=-1021/1024   fid_lb=2039/2048
Q57 (4,32)    : leak=3/64         cond=-61/64       fid_lb=119/128
Q57 (2,64)    : leak=3/1024       cond=-1021/1024   fid_lb=2039/2048
Bogus (0,4)   : leak=0            cond=-1           fid_lb=1
ALL_DOMAIN_AND_GUARD_CHECKS_PASSED
DISTINCT_OUTPUTS_COUNT= 9 out_of 12
Q57_(1,32)_vs_Bogus_(0,4)_distinct= True
```

### Stage 6 Adversarial Refutation Summary and Honest Caveats

- **Refuter A (`scripts/refute_q36_quantum.py`, `results/refute_q36_quantum_out.json`):**
  Returned `UNREFUTED` on all P-010 falsifiers: exact code distances (`3` and
  `2`) via exhaustive Pauli search, Choi CPTP residuals `<= 6.19e-15` and PSD
  eigenvalues `>= -8.85e-16`, `200` fresh Haar states and `25` mixed states per
  complement (`min_F >= 1 - 1.9e-15`), `5/5` independent 20-seed batches,
  `100`-seed batch, `200/200` `n=6` batches, and `50/50` `n=8` batches all
  passed every P-010 threshold.
- **Refuter B (`scripts/refute_q36_formalgen.py`):** Confirmed core C1
  stabilizer algebra, partial traces (`<= 1.24e-16`), textbook Laflamme/Bell
  codewords, exhaustive Pauli Knill-Laflamme checks, and Lean 4.37.1 seal
  digests, and raised concrete FormalGen/reference defects that are now
  remediated or transparently scoped:
  1. **Vacuous constant bridge (`[A6]`) -> FIXED:** Replaced with the
     input-dependent quadratic ratio surrogate `3 * (b/g)^2`; `9/12` distinct
     exact outputs across the test suite (`Q57 (1,32) -> (-1021/1024, 2039/2048)`
     vs `Bogus (0,4) -> (-1, 1)`).
  2. **Domain/guard contradiction & false `F=1` law (`[A5]`, `[B9]`) -> FIXED:**
     Replaced `F=1` under guard `logical_leakage_bits == 0` with the exact
     proved Schmidt purity identity and Barnum-Knill/Renyi Petz `F_e` lower
     bound `1 - (3/2) * logical_leakage_bits`, valid across the entire
     `[0.0, 0.48] x [1.0, 1.0]` box and satisfied by every measured Haar draw
     (`lb_slack >= +0.00511` at `n=8`, `+0.01662` at `n=6`).
  3. **Entry domain excluding C1 codes (`[A5]`) -> FIXED:** Widened constraint
     from `0.125 * g` to `0.40 * g`, containing Q57, `[[4,2,2]]`, `[[5,1,3]]`,
     and all sub-half `n=6, 8` Haar states.
  4. **Receipt vs structural chain (`[A3]`) -> CLARIFIED:** `q36` chains
     cryptographically to `q57` (`bdde0efb...`), which chains directly to `q25`
     (`6d6e99ad...`, bypassing `q07`). Cryptographic receipt chain:
     `q25_sigma -> q57_mera_holography -> q36_bohm`. FormalGen typed structural
     chain: `q25_sigma -> q07_multiscale -> q57_mera_holography -> q36_bohm`.
  5. **Finite-`n` isometric Page bias & seed sensitivity (`[B8]`, `[B8b]`) ->
     FIXED HELPER & DISCLOSED:** The preregistered P-010 formula
     `3/(4^(n/2-m+1)*ln 2)` omits the isometric `rho_R = I_2/2` shift
     `-3/(2^(n+2)*ln 2)` (`-23.4%` bias at `n=6, m=1`, `-23.6%` at `n=8, m=1`,
     vanishing as `2^(-n)`), masked by the `0.04`-bit tolerance. Fixed
     `page_mi_exact_pure_bits` (no longer hardcodes `S(R)=1.0`), added
     `page_mi_isometric_leading_bits` (which agrees with our 20-draw means to
     `0.0009`-`0.0091` bits), and recorded empirical `N=20` seed failure rates
     at `n=6` against the biased P-010 formula (`0/200` in Refuter A; `2/200`
     in Refuter B). Because our preregistered run passes P-010 verbatim and
     matches the true isometric Page curve even more tightly (`err_iso <=
     0.0092` bits), C2 remains `VERIFIED`.
  6. **Mechanization scope, wire labels, doc drift, and `DF-EMB-02` (`[A1]`,
     `[A4]`, `[A5]`, `[A7]`, `[B5]`) -> FIXED & DISCLOSED:** Renamed
     `logical_leakage_bits` wire label to `logical_mutual_info_bits`; tightened
     all field boxes to exact image bounds; updated docstrings to `Lean 4.37.1`;
     expanded sealed tests from `44/44` to `56/56`. Lean `4.37.1` kernel-checks
     the exact rational witness and chain-transfer equations (`q36_bohm` is not
     in `equations._FINITE_MODELS`; quantum theorems are proved analytically and
     checked numerically, not formalized in Mathlib). Finally, `DF-EMB-02`
     (`~1.89` on `[[5,1,3]]` Haar codewords) matches an unencoded product qubit
     (`~1.88`) and measures complex-vs-real rank doubling, NOT QEC enfolding.

## Status

**Status:** VERIFIED

Both C1 and C2 pass every preregistered P-010 criterion and all in-experiment
controls after Stage 6 refutation review and remediation, yielding overall
`MIN(VERIFIED, VERIFIED) = VERIFIED`.

## Provenance

- **Authorship (Prime Rule compliance):** This fresh Stage 4 informed verifier
  designed, wrote, and Stage-6-remediated `q36_bohm/scripts/run_q36_bohm.py`,
  `q36_bohm/scripts/seal_q36_evidence.py`, and
  `q36_bohm/q36_bohm.mechanism.json` from scratch using only the Python
  standard library, `numpy`, `scipy`, and the permitted shared verification
  layer `THOUGHT/LAB/FORMALGEN/` and `THOUGHT/LAB/_lib/receipt.py`. No file
  under `v2_2/`, `QCAT_HOLO/`, `_archive/run_p008/`, any other FORMULA version,
  or any other question's `scripts/` directory was opened, read, copied,
  imported, or executed. The `predecessor` frontmatter path was copied
  verbatim as a history pointer only.
- **Context brief cited:**
  `q36_bohm/_packets/brief_2026-12-26_v2.md`
  (`sha256: e34d2475940af92a4a149e46a60d6b07ea8622763c59081465bfb0acde05a44a`).
- **Stage 6 refutation artifacts read (unmodified):**
  - `q36_bohm/scripts/refute_q36_quantum.py`
  - `q36_bohm/results/refute_q36_quantum_out.json`
  - `q36_bohm/scripts/refute_q36_formalgen.py`
- **Verified upstream v2_3 premise receipts:**
  - Q57 (`q57_mera_holography`, chained as `upstream_receipt_hash`):
    `bdde0efb63ad9fe6346f4c572b28af1e08a890ba1db45d113a5d80e3a1a5957d`
    (its `upstream_receipt_hash` points directly to Q25, bypassing Q7)
  - Q7 (`q07_multiscale`, structural chain step only; chains to Q25):
    `87e0065e63aa168a6c0a3b7c0195ba60fe6f5f667d0cfb030d3f34155f6474a0`
  - Q25 (`q25_sigma`, receipt root):
    `6d6e99add152015c1a2bb4d19254af4c5c8c8b3ec9da568e1936b1999783aa9a`
- **Files read during initial verification and Stage 6 remediation:**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/_packets/brief_2026-12-26_v2.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/HYPOTHESIS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/scripts/refute_q36_quantum.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/results/refute_q36_quantum_out.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/scripts/refute_q36_formalgen.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/VERDICT_SCHEMA.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/RUNBOOK.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/validate_verdict.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/_meta/questions.yaml`
  - `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/PREDICTIONS.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/q57_mera_holography.mechanism.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/VERDICT.md`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/q07_multiscale.mechanism.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/{q25_sigma,q07_multiscale,q57_mera_holography}/results/evidence_*.json` (receipt metadata check only)
  - `THOUGHT/LAB/FORMALGEN/formalgen/{pipeline,equations,schema,diagnostics}.py`
  - Canonical wire inspection command:
    `PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMALGEN/cli.py wires`
- **Implementer parameter and seed choices:**
  - `dtype`: `complex128` throughout; `MASTER_SEED = 20261226` (`spawn(8)`),
    plus independent `SeedSequence([20261226, 42201])` for `[[4,2,2]] k=1
    {|00>, |01>}`.
  - `N_HAAR_LOGICAL_STATES = 25` per complement (`>= 20` required).
  - `N_HAAR_ISOMETRIES = 20` independent Mezzadri Ginibre-QR draws per `n`.
  - `EIG_CLIP = 1e-30`; Petz support tolerance `1e-12`; `participation_ratio`
    threshold `1e-14`.
- **Runtime environment:** Python `3.14.4`, `numpy 2.5.1`, `scipy 1.18.0`,
  Lean `4.37.1` (`leanprover--lean4---v4.37.1/bin/lean`).
- **Scope limits:** No git commands were run. All writes stayed strictly
  inside `q36_bohm/` (refuter files untouched). All authored files are strict
  7-bit ASCII.
