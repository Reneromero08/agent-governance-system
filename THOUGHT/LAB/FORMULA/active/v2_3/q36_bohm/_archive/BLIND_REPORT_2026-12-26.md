# Stage 9 Blind Verification Report: Q36 (q36_bohm)

Date: 2026-12-26
Packet: `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/_packets/packet_2026-12-26.md`
Packet SHA-256: `6c10f3f37911f9948ed844fa8fbe5e5c2aa9464fe40d057379ab8bb7eb8e39d8` (verified)
Independent Conclusion: **VERIFIED** (C1: PASS, C2: PASS on both contiguous and random subsets)

## 1. Hypothesis Under Test

In quantum error-correcting stabilizer codes and Haar-random holographic isometric encoders, logical information is enfolded nonlocally across physical carriers:

- **C1 (Exact implicate inaccessibility below code distance on stabilizer codes):** On the `[[5,1,3]]` five-qubit perfect code (`n=5, k=1, d=3, t=DF-QEC-01=1`) and the `[[4,2,2]]` four-qubit error-detecting code (`n=4, k=2, d=2, t=DF-QEC-01=0`), every physical subset `S` with `|S| < d` must have max pairwise logical trace distance `<= 1e-12` and logical quantum mutual information `I(R; S) <= 1e-12` bits with a maximally entangled reference register `R`; every complementary subset `S^c` with `|S^c| >= n - (d - 1)` must recover at least 20 Haar-random logical states with min fidelity `>= 1 - 1e-12` via an explicit state-independent isometric/Petz recovery map; and an unencoded product-state control `|psi> tensor |0>^(n-1)` must leak trace distance `>= 0.99` and `I(R; S_0) >= 0.99` bits to single qubit `S_0 = {0}`.
- **C2 (Page-calibrated continuous Haar isometric enfolding and phase transition):** Across 20 independent Haar-random isometric encoders `V: C^2 -> (C^2)^{tensor n}` at `n=6` and `n=8`, encoding one half of a Bell pair with reference qubit `R` must satisfy:
  - `n=8`, `|S|=1` (`n/2 - 3`): mean `I(R; S) <= 0.05` bits; `|S|=7` (`n/2 + 3`): mean `I(R; S) >= 1.95` bits; jump `>= 1.90` bits.
  - 1-qubit offset (`n=6`: `|S|=2` vs `4`; `n=8`: `|S|=3` vs `5`): mean `I(R; S) <= 0.32` bits below half, `>= 1.68` bits above half, jump `>= 1.36` bits.
  - Analytical Page agreement: `|mean I(R; S) - 3 / (4^(n/2 - m + 1) * ln 2)| <= 0.04` bits for all `m < n/2` (`n=6`: `m=1,2`; `n=8`: `m=1,2,3`).
  - Complementary conservation: `max |I(R; S) + I(R; S^c) - 2.0| <= 1e-12` bits.
  - Classical GHZ-dephased copy negative control: `I(R; S) >= 0.99` bits on every single-qubit subset `|S|=1`.

Failing any sub-condition falsifies the corresponding claim.

## 2. Method

All code was authored fresh from scratch in strict 7-bit ASCII at:
`THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/scripts/blind_control_2026-12-26/verify_q36_blind.py`

Runtime environment:
- Python `3.14.4` (`.venv-linux/bin/python`), `numpy 2.5.1`, `scipy 1.18.0`
- Single-thread BLAS: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`
- Wall-clock runtime: `1.441 s` (first run)

Exact numerical construction and procedures:
1. **Stabilizer codes in `complex128`:**
   - `[[5,1,3]]`: built `g1=XZZXI`, `g2=IXZZX`, `g3=XIXZZ`, `g4=ZXIXZ`, `Z_L=ZZZZZ`, `X_L=XXXXX` in `C^32`. Found `|0_L>` as the unique `+5` eigenstate of `g1+g2+g3+g4+Z_L`, defined `|1_L> = X_L |0_L>`, and independently cross-checked against the unique `+5` eigenstate of `g1+g2+g3+g4-Z_L`. Verified full Pauli commutation/anticommutation, projector trace `2.0`, projector match `V V^dagger`, and isometry `V^dagger V = I_2`.
   - `[[4,2,2]]`: built `g1=XXXX`, `g2=ZZZZ`, `Z_L1=ZZII`, `Z_L2=ZIZI`, `X_L1=XIXI`, `X_L2=XXII` in `C^16`. Found `|00_L>` as the unique `+4` eigenstate of `g1+g2+Z_L1+Z_L2`, generated `|ab_L> = X_L1^a X_L2^b |00_L>`, and independently cross-checked each against the unique `+4` eigenstate of `g1+g2+(-1)^a Z_L1+(-1)^b Z_L2`. Verified projector trace `4.0`, projector match, logical operator flips, and `V^dagger V = I_4`. Evaluated full `k=2` (`C^4`) plus both `k=1` subspaces: `k1_q1 = span{|00_L>, |10_L>}` and `k1_q2 = span{|00_L>, |01_L>}`.
2. **Exhaustive sub-distance and diagnostic subset checks (C1):**
   - Enumerated all `C(5,1)=5` and `C(5,2)=10` subsets (`|S| < 3`) for `[[5,1,3]]` and all `C(4,1)=4` subsets (`|S| < 2`) for `[[4,2,2]]`, plus all larger subsets `|S| >= d` for completeness.
   - Exact trace distance `0.5 * sum(|eigvalsh(rho - sigma)|)` across `{|0_L>, |1_L>, |+_L>, |+i_L>}` for `k=1`, across `{|00_L>, |01_L>, |10_L>, |11_L>}` for `k=2`, and additionally across all 16 tensor-product probes `{|0>, |1>, |+>, |+i>}^{tensor 2}` for `k=2`.
   - Mutual information `I(R; S) = S(R) + S(S) - S(RS)` in bits computed independently via (a) pure-state bipartition `svdvals` and (b) explicit partial-trace density matrix `eigvalsh`, cross-checking their difference.
3. **Explicit state-independent erasure recovery (C1):**
   - On every complementary subset `S^c` with `|S^c| >= n - (d - 1)` (16 subsets for `[[5,1,3]]`; 5 subsets each for `[[4,2,2]]` `k=2`, `k1_q1`, `k1_q2`), constructed the erasure Kraus operators `A_e = (I_{S^c} tensor <e|_S) V` and cross-checked `N(rho_L)` against direct partial trace of `V |phi>`.
   - Constructed the exact CPTP Petz recovery map for maximally mixed reference `sigma = I / d_L`, `K_e = A_e^dagger N(I)^{-1/2,+}`, completed with `K_null,m = |0><m|` on `ker(N(I))` to guarantee trace preservation `sum K_k^dagger K_k = I_{S^c}` on all of `L(H_{S^c})`.
   - Independently constructed the exact isometric/unitary Uhlmann/Stinespring decoder `W_dec: H_{S^c} -> C^{d_L} tensor C^{r_E}` from the eigendecomposition of the Knill-Laflamme Gram matrix `c_{e1,e2} = Tr(A_{e1}^dagger A_{e2}) / d_L`. On exact minimal complements `|S^c| = n - (d-1) = 3`, `W_dec` is a full unitary on `C^8` for both `[[5,1,3]]` (`dim_E = 4, d_L = 2`) and `[[4,2,2]] k=2` (`dim_E = 2, d_L = 4`).
   - Evaluated `N_HAAR_LOGICAL_STATES = 30` (`>= 20`) Haar-random logical states per code/subspace plus exact entanglement fidelity on `|Psi_RC>`.
4. **Unencoded controls (C1):** Evaluated `|psi> tensor |0>^(n-k_eff)` on every single qubit `q = 0 .. n-1` (checking `S_0 = {0}`) for `(n=5, k=1)`, `(n=4, k=1)`, and `(n=4, k=2)`.
5. **Registry metrics `DF-EMB-01` and `DF-EMB-02`:** Computed `DF-EMB-01` participation ratio `(sum ev)^2 / sum(ev^2)` on reduced states `rho_S`, `rho_{RS}`, codeword subspaces, and probe Gram matrices. Because `DF-EMB-02` originates on real vs complexified embeddings and is not thresholded by C1/C2, reported four explicit, unlabeled-free operationalizations on codewords and Haar-encoded logical ensembles without tuning.
6. **Mezzadri Haar-random isometric encoders (C2):**
   - For `n=6` (`2^6 = 64`) and `n=8` (`2^8 = 256`), drew `N_HAAR_ENCODERS = 20` independent isometries `V: C^2 -> C^(2^n)` via complex Ginibre matrix `Z = (G_re + i G_im) / sqrt(2)`, reduced QR `Z = Q R`, and positive-diagonal phase correction `V = Q * diag(R_jj / |R_jj|)`. Verified exact reconstruction `V R_pos = Z`, strictly positive `Re(diag(R_pos))`, and `V^dagger V = I_2`.
   - For each `m = 1 .. n - 1`, evaluated both canonical contiguous subsets `[0, ..., m-1]` and one uniformly drawn random subset of size `m` per seed. Computed `I(R; S)` and `I(R; S^c)` via both bipartition `svdvals` and explicit partial-trace `eigvalsh`, checking `|I(R; S) + I(R; S^c) - 2.0|` and comparing every `m < n/2` mean against the packet formula `3 / (4^(n/2 - m + 1) * ln 2)` and the exact finite-dimension Page harmonic entropy formula.
   - Evaluated classical GHZ-dephased control `rho_cl = 0.5 |0>_R<0| tensor |0..0><0..0| + 0.5 |1>_R<1| tensor |1..1><1..1|` on every single-qubit subset `|S|=1` for `n=6` (cross-checked against explicit full `128x128` matrix partial trace, error `0.0`) and `n=8`.
7. **Deterministic seeding:** `MASTER_SEED = 20261226`, partitioned via `np.random.SeedSequence(20261226).spawn(6)` into independent streams for `(c1_513, c1_422_k2, c1_422_k1_q1, c1_422_k1_q2, c2_n6, c2_n8)`. Each `c2` stream spawned `21` child streams (`20` encoders + `1` random-subset generator). Re-running produced identical JSON payloads (excluding `elapsed_seconds`).

## 3. Verbatim Commands, Output Excerpts, and Exit Codes

### 3.1 Quarantine and packet integrity check
Command:
```bash
test -e .quarantine && echo "QUARANTINE_PRESENT" || echo "QUARANTINE_ABSENT"; sha256sum THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/_packets/packet_2026-12-26.md
```
Exit code: `0`
Output:
```text
QUARANTINE_ABSENT
6c10f3f37911f9948ed844fa8fbe5e5c2aa9464fe40d057379ab8bb7eb8e39d8  THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/_packets/packet_2026-12-26.md
```

### 3.2 Blind verification run
Command:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/scripts/blind_control_2026-12-26/verify_q36_blind.py
```
Exit code: `0`
Verbatim output:
```text
OVERALL_STATUS=VERIFIED
C1_PASS=True
C2_PASS=True (contig=True, random=True)
ELAPSED_S=1.441

-- C1 KEY METRICS --
[[5,1,3]] xl_err=2.220e-16 sub_n=15 max_td=3.608e-16 max_mi=8.882e-16 rec_n=16 min_fid_petz=0.999999999999999 min_fid_uhlmann=0.999999999999999
[[4,2,2]] k=2 log_err=0.000e+00 sub_n=4 max_td=0.000e+00 max_td_ext=2.220e-16 max_mi=0.000e+00 rec_n=5 min_fid_petz=0.999999999999999 min_fid_uhlmann=0.999999999999999
[[4,2,2]] k=1 q1: max_td=1.110e-16 max_mi=0.000e+00 min_fid_petz=0.999999999999999
[[4,2,2]] k=1 q2: max_td=1.110e-16 max_mi=0.000e+00 min_fid_petz=0.999999999999999
Unencoded ctrl n=5 k=1 S0: td=1.000000 mi=2.000000
Unencoded ctrl n=4 k=1 S0: td=1.000000 mi=2.000000
Unencoded ctrl n=4 k=2 S0: td=1.000000 mi=2.000000

-- C2 KEY METRICS --
n=6: max_iso_err=9.966e-16 max_cons_svd=1.776e-15 max_cons_eig=1.776e-15 max_svd_eig_diff=1.776e-15 ghz_min_mi=1.000000
  m=1: contig=0.044211 (sem=0.003024) random=0.051113 (sem=0.005532) page_pkt=0.067626 err_c=0.023416 err_r=0.016513
  m=2: contig=0.252973 (sem=0.011815) random=0.249335 (sem=0.010809) page_pkt=0.270505 err_c=0.017533 err_r=0.021170
  m=3: contig=0.999595 (sem=0.010456) random=1.014114 (sem=0.012541) page_pkt=n/a err_c=n/a err_r=n/a
  m=4: contig=1.729779 (sem=0.011120) random=1.752562 (sem=0.006971) page_pkt=n/a err_c=n/a err_r=n/a
  m=5: contig=1.939387 (sem=0.007106) random=1.947095 (sem=0.005863) page_pkt=n/a err_c=n/a err_r=n/a
n=8: max_iso_err=7.023e-16 max_cons_svd=2.220e-15 max_cons_eig=2.665e-15 max_svd_eig_diff=2.665e-15 ghz_min_mi=1.000000
  m=1: contig=0.011213 (sem=0.001258) random=0.015177 (sem=0.001282) page_pkt=0.016907 err_c=0.005694 err_r=0.001730
  m=2: contig=0.064422 (sem=0.003980) random=0.064231 (sem=0.002916) page_pkt=0.067626 err_c=0.003204 err_r=0.003395
  m=3: contig=0.266008 (sem=0.006061) random=0.271837 (sem=0.004575) page_pkt=0.270505 err_c=0.004497 err_r=0.001331
  m=4: contig=1.002107 (sem=0.004909) random=0.989999 (sem=0.005478) page_pkt=n/a err_c=n/a err_r=n/a
  m=5: contig=1.728290 (sem=0.004778) random=1.733553 (sem=0.005205) page_pkt=n/a err_c=n/a err_r=n/a
  m=6: contig=1.936336 (sem=0.002210) random=1.939542 (sem=0.003506) page_pkt=n/a err_c=n/a err_r=n/a
  m=7: contig=1.986742 (sem=0.001405) random=1.985780 (sem=0.001277) page_pkt=n/a err_c=n/a err_r=n/a

-- FAILED CHECKS --
NONE
```

### 3.3 Determinism, Uhlmann unitary verification, and ASCII check
Exit code: `0`
Output excerpt:
```text
DETERMINISTIC_MATCH= True
code_513: total_rec=16, full_unitary=10, max_u_err=2.6700381777348642e-15, max_iso_err=3.717e-15
code_422_k2: total_rec=5, full_unitary=4, max_u_err=0.0, max_iso_err=8.882e-16
code_422_k1_q1: total_rec=5, full_unitary=0, max_u_err=None, max_iso_err=6.280e-16
code_422_k1_q2: total_rec=5, full_unitary=0, max_u_err=None, max_iso_err=6.280e-16
c1_stabilizer_results.json bytes= 78918 sha256= bd9fb559d001c086775098d4b26d6cc3bcd20ecf80d5bf5aa2f63ae8b87bc17e non_ascii= 0
c2_haar_page_results.json bytes= 257404 sha256= c69f7747d25335574a5345729250025051909160690147b63f68e34674aa034d non_ascii= 0
summary.json bytes= 10850 sha256= dc6e0cc4895890cb1f16b99a31843f9068a2e62e916f941c120d96cfabaddf7c non_ascii= 0
verify_q36_blind.py bytes= 63511 sha256= d2ce65012d84c18cdcc6a56e0fa709767f36fbe778b9921dcb6463aaaba0c01d non_ascii= 0
```

## 4. Numeric Results Summary

### 4.1 C1 Stabilizer Construction Checks

| Code | Parameter | Value | Threshold | Pass |
|---|---|---|---|---|
| `[[5,1,3]]` | `d`, `t = DF-QEC-01` | `d=3`, `t=1` | exact | PASS |
| `[[5,1,3]]` | `||X_L |0_L> - |1_L>||` | `2.220e-16` | `<= 1e-14` | PASS |
| `[[5,1,3]]` | `max ||g_i |psi_L> - |psi_L>||` | `7.577e-16` | `<= 1e-14` | PASS |
| `[[5,1,3]]` | `max [g_i, g_j]`, `{X_L, Z_L}` | `0.0`, `0.0` | exact | PASS |
| `[[5,1,3]]` | Independent `|1_L>` overlap / diff | `1.0000000000000002` / `1.006e-15` | exact | PASS |
| `[[5,1,3]]` | `Tr(P_C)`, `||P_C - V V^dag||_F`, `||V^dag V - I_2||_F` | `2.0`, `9.109e-16`, `4.152e-16` | exact | PASS |
| `[[4,2,2]]` | `d`, `t = DF-QEC-01` | `d=2`, `t=0` | exact | PASS |
| `[[4,2,2]]` | `max ||g_i |ab_L> - |ab_L>||` | `0.0` | `<= 1e-14` | PASS |
| `[[4,2,2]]` | `max` logical operator error | `0.0` | `<= 1e-14` | PASS |
| `[[4,2,2]]` | Min independent eigenstate overlap | `1.0000000000000002` | exact | PASS |
| `[[4,2,2]]` | `Tr(P_C)`, `||P_C - V V^dag||_F`, `||V^dag V - I_4||_F` | `4.0`, `4.441e-16`, `4.441e-16` | exact | PASS |

### 4.2 C1 Sub-Distance Inaccessibility, Complementary Recovery, and Unencoded Controls

| Code / Subspace | `|S| < d` count | Max pairwise TD | Max `I(R; S)` (bits) | `|S^c| >= n-(d-1)` count | Min Petz fidelity (30 states) | Min Uhlmann fidelity (30 states) | Min ent. fid. | Max CPTP err | Max KL err | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| `[[5,1,3]]` (`k=1, d=3`) | 15 (`C(5,1)=5, C(5,2)=10`) | `3.608e-16` | `8.882e-16` | 16 (`10+5+1`) | `0.9999999999999989` | `0.9999999999999989` | `0.9999999999999993` | `6.037e-15` | `4.152e-16` | PASS |
| `[[4,2,2]]` (`k=2, d=2`) | 4 (`C(4,1)=4`) | `0.0` (ext 16 probes: `2.220e-16`) | `0.0` | 5 (`4+1`) | `0.9999999999999993` | `0.9999999999999994` | `1.0000000000000000` | `6.280e-16` | `0.0` | PASS |
| `[[4,2,2]]` (`k=1, q1`) | 4 (`C(4,1)=4`) | `1.110e-16` | `0.0` | 5 (`4+1`) | `0.9999999999999993` | `0.9999999999999996` | `0.9999999999999997` | `4.441e-16` | `0.0` | PASS |
| `[[4,2,2]]` (`k=1, q2`) | 4 (`C(4,1)=4`) | `1.110e-16` | `0.0` | 5 (`4+1`) | `0.9999999999999993` | `0.9999999999999996` | `0.9999999999999997` | `4.441e-16` | `0.0` | PASS |

Notes on `|S| >= d` transition (informational):
- `[[5,1,3]]`: at `m=3` (10 subsets) and `m=4` (5 subsets), `max_td = 1.0`, `I(R; S) = 2.0` bits exactly.
- `[[4,2,2]]` `k=2`: at `m=2` (6 subsets), `max_td = 1.0`, `I(R; S) = 2.0` bits; at `m=3` (4 subsets), `max_td = 1.0`, `I(R; S) = 4.0` bits.
- `[[4,2,2]]` `k=1` (`q1` and `q2`): at `m=2`, `max_td = 1.0`, `I(R; S) = 1.0` bit; at `m=3`, `max_td = 1.0`, `I(R; S) = 2.0` bits.
- Petz vs Uhlmann recovered state max Frobenius difference: `1.181e-15` (`[[5,1,3]]`), `3.699e-16` (`[[4,2,2]] k=2`), `4.182e-16` (`[[4,2,2]] k1_q1`), `4.159e-16` (`[[4,2,2]] k1_q2`).
- Note on `[[4,2,2]]` `k1_q1`/`k1_q2` `I(R; S)` at `m=1`: raw `svdvals` gave `-2.220e-16` bits (floating-point roundoff; `sub_distance_max_mi_bits` accumulator initialized at `0.0`, exact theoretical value is `0.0`).

Unencoded product-state negative controls (`|psi> tensor |0>^(n-k_eff)`):

| Control | `S_0 = {0}` max pairwise TD | `S_0 = {0}` `I(R; S_0)` (bits) | Other qubits `I(R; {q})` | Threshold | Pass |
|---|---|---|---|---|---|
| `n=5, k=1` | `1.000000` | `2.000000` | `0.0` (`q=1..4`) | `>= 0.99` | PASS |
| `n=4, k=1` | `1.000000` | `2.000000` | `0.0` (`q=1..3`) | `>= 0.99` | PASS |
| `n=4, k=2` | `1.000000` | `2.000000` | `2.0` (`q=1`), `0.0` (`q=2,3`) | `>= 0.99` | PASS |

### 4.3 Registry Metrics `DF-EMB-01` and `DF-EMB-02`

`DF-EMB-01` participation ratio on reduced density matrices `rho_S` (of `|Psi_RC>` and pure `|0_L>`):
- `[[5,1,3]]`: `PR(rho_S, Bell) = 2.0` (`m=1`), `4.0` (`m=2`), `8.0` (`m=3`), `4.0` (`m=4`). Pure `|0_L>`: `2.0` (`m=1`), `4.0` (`m=2`), `4.0` (`m=3`), `2.0` (`m=4`). Code subspace `V V^dag / 2`: `2.0`.
- `[[4,2,2]]` `k=2`: `PR(rho_S, Bell) = 2.0` (`m=1`), `4.0` (`m=2`), `8.0` (`m=3`). Pure `|00_L>`: `2.0` (`m=1,2,3`). Code subspace `V V^dag / 4`: `4.0`.
- `[[4,2,2]]` `k=1` (`q1` and `q2`): `PR(rho_S, Bell) = 2.0` (`m=1`), `[2.0, 4.0]` (`m=2`), `4.0` (`m=3`). Code subspace: `2.0`.
- Haar `n=6` (mean `PR(rho_S)` contig): `1.9416` (`m=1`), `3.6320` (`m=2`), `5.5095` (`m=3`), `5.4429` (`m=4`), `3.6508` (`m=5`).
- Haar `n=8` (mean `PR(rho_S)` contig): `1.9864` (`m=1`), `3.9024` (`m=2`), `7.1526` (`m=3`), `10.8073` (`m=4`), `10.7447` (`m=5`), `7.1753` (`m=6`), `3.9071` (`m=7`).

`DF-EMB-02` ratios (informational; four explicit operationalizations reported, not part of C1/C2 falsifiers):

| Code / Subspace | `PR(realified [Re,Im] cov) / PR(cpx cov)` | `PR(cpx cov) / PR(Re-proj cov)` | `PR(cpx probe Gram) / PR(Re probe Gram)` | `comp-basis PR(cpx) / PR(Re-proj)` |
|---|---|---|---|---|
| `[[5,1,3]]` (`dim=32`) | `1.8086` (`3.3018 / 1.8256`) | `1.0201` (`1.8256 / 1.7896`) | `0.8333` (`1.7778 / 2.1333`) | `1.1420` (`24.7500 / 21.6725`) |
| `[[4,2,2]] k=2` (`dim=16`) | `1.7178` (`6.3367 / 3.6888`) | `1.0736` (`3.6888 / 3.4361`) | `1.0000` (`4.0000 / 4.0000`) | `1.1264` (`5.5980 / 4.9699`) |
| `[[4,2,2]] k=1 q1` (`dim=16`) | `1.8374` (`3.6188 / 1.9696`) | `1.0032` (`1.9696 / 1.9632`) | `0.8333` (`1.7778 / 2.1333`) | `1.0724` (`2.9795 / 2.7783`) |
| `[[4,2,2]] k=1 q2` (`dim=16`) | `1.8390` (`3.5433 / 1.9267`) | `0.9650` (`1.9267 / 1.9965`) | `0.8333` (`1.7778 / 2.1333`) | `1.0786` (`3.1095 / 2.8830`) |

### 4.4 C2 Haar-Random Isometric Encoders, Page Curve, Conservation, and GHZ Control

Per-size summary across 20 independent Mezzadri Haar isometries (`V^dag V = I_2`, max error `9.966e-16` at `n=6` and `7.023e-16` at `n=8`):

| `n` | `m` | Contig mean (SEM) | Random mean (SEM) | Packet Page `3/(4^(n/2-m+1) ln 2)` | Contig abs err | Random abs err | Exact Page harmonic (iso-naive) |
|---|---|---|---|---|---|---|---|
| 6 | 1 | `0.044211` (`0.003024`) | `0.051113` (`0.005532`) | `0.067626` | `0.023416` | `0.016513` | `0.067538` |
| 6 | 2 | `0.252973` (`0.011815`) | `0.249335` (`0.010809`) | `0.270505` | `0.017533` | `0.021170` | `0.270153` |
| 6 | 3 | `0.999595` (`0.010456`) | `1.014114` (`0.012541`) | n/a | n/a | n/a | n/a |
| 6 | 4 | `1.729779` (`0.011120`) | `1.752562` (`0.006971`) | n/a | n/a | n/a | n/a |
| 6 | 5 | `1.939387` (`0.007106`) | `1.947095` (`0.005863`) | n/a | n/a | n/a | n/a |
| 8 | 1 | `0.011213` (`0.001258`) | `0.015177` (`0.001282`) | `0.016907` | `0.005694` | `0.001730` | `0.016901` |
| 8 | 2 | `0.064422` (`0.003980`) | `0.064231` (`0.002916`) | `0.067626` | `0.003204` | `0.003395` | `0.067604` |
| 8 | 3 | `0.266008` (`0.006061`) | `0.271837` (`0.004575`) | `0.270505` | `0.004497` | `0.001331` | `0.270417` |
| 8 | 4 | `1.002107` (`0.004909`) | `0.989999` (`0.005478`) | n/a | n/a | n/a | n/a |
| 8 | 5 | `1.728290` (`0.004778`) | `1.733553` (`0.005205`) | n/a | n/a | n/a | n/a |
| 8 | 6 | `1.936336` (`0.002210`) | `1.939542` (`0.003506`) | n/a | n/a | n/a | n/a |
| 8 | 7 | `1.986742` (`0.001405`) | `1.985780` (`0.001277`) | n/a | n/a | n/a | n/a |

Preregistered C2 criterion checks:

| Criterion | Contig | Random | Threshold | Pass |
|---|---|---|---|---|
| `n=8, |S|=1` | `0.011213` | `0.015177` | `<= 0.05` | PASS |
| `n=8, |S|=7` | `1.986742` | `1.985780` | `>= 1.95` | PASS |
| `n=8, jump (7-1)` | `1.975529` | `1.970602` | `>= 1.90` | PASS |
| `n=6, |S|=2` | `0.252973` | `0.249335` | `<= 0.32` | PASS |
| `n=6, |S|=4` | `1.729779` | `1.752562` | `>= 1.68` | PASS |
| `n=6, jump (4-2)` | `1.476807` | `1.503226` | `>= 1.36` | PASS |
| `n=8, |S|=3` | `0.266008` | `0.271837` | `<= 0.32` | PASS |
| `n=8, |S|=5` | `1.728290` | `1.733553` | `>= 1.68` | PASS |
| `n=8, jump (5-3)` | `1.462282` | `1.461716` | `>= 1.36` | PASS |
| Max Page abs err (`m < n/2`) | `0.023416` (`n=6, m=1`) | `0.021170` (`n=6, m=2`) | `<= 0.04` | PASS |
| `n=6` conservation `max |I(R;S)+I(R;S^c)-2|` | `1.776e-15` (SVD), `1.776e-15` (eig) | (both) | `<= 1e-12` | PASS |
| `n=8` conservation `max |I(R;S)+I(R;S^c)-2|` | `2.220e-15` (SVD), `2.665e-15` (eig) | (both) | `<= 1e-12` | PASS |
| `n=6` GHZ-dephased control (all 6 qubits) | `1.000000` (min=max) | n/a | `>= 0.99` | PASS |
| `n=8` GHZ-dephased control (all 8 qubits) | `1.000000` (min=max) | n/a | `>= 0.99` | PASS |

Cross-check: max `|I_svd - I_eig|` was `1.776e-15` at `n=6` and `2.665e-15` at `n=8`; explicit full `128x128` GHZ-dephased partial trace agreed with pure-component partial trace to `0.0` at `n=6`.

## 5. Independent Status Conclusion and Methodological Observations

**Conclusion: `VERIFIED`.** Every preregistered sub-criterion of C1 (22/22 checks) and C2 (14/14 contiguous checks, 14/14 random-subset checks, and 6/6 shared conservation/control checks) passes with substantial margin (machine precision `<= 1e-14` for C1 exact algebraic checks and conservation; `<= 0.0234` bits vs `0.04` bits tolerance for Page agreement).

Methodological observations (non-falsifying, noted for scientific precision):
1. **O(2^-n) finite-size offset in the analytical Page curve formula:** In C2 at `n=6, m=1`, both the contiguous mean (`0.044211 +- 0.003024`) and random-subset mean (`0.051113 +- 0.005532`) lie systematically below the packet formula `3 / (4^(n/2-m+1) * ln 2) = 0.067626`. An independent out-of-band 500-draw Monte Carlo diagnostic (seed `99999`, not written to result artifacts) confirmed this is a real finite-size effect rather than a bug: for `m << n/2`, both Haar-random isometries (`MC_iso = 0.051165 +- 0.001068` at `n=6, m=1`) and generic Haar pure states (`MC_gen = 0.050555 +- 0.001031`) match the exact generic-state Page harmonic mutual information `S_Page(R) + S_Page(S) - S_Page(RS) = 0.050654` bits (which subtracts `1 - S_Page(R) ~ 3 / (2^(n+2) * ln 2) = 0.0169` bits at `n=6` and `0.0042` bits at `n=8` from the packet's leading-order formula). At `n=6, m=1` the leading-order formula's `0.0169` bit bias accounts for most of the `0.0165-0.0234` bit gap; at `m = n/2`, exact complementary conservation pins isometric encoders to `1.000` bit (`MC_iso = 0.9988 +- 0.0025` at `n=6, m=3` vs generic `0.9831`). The `0.04` bit tolerance absorbs this offset at both `n=6` and `n=8`, though at `n=4` it would dominate.
2. **Non-uniqueness of `DF-EMB-02` on stabilizer codewords:** `DF-EMB-02` is defined in `VARIABLES.md` on real vs complexified embeddings (`~1.6x-1.9x observed`). On stabilizer codewords there is no single canonical definition, so four transparent operationalizations are reported (`0.83x` to `1.84x`). In particular, `PR([Re(z), Im(z)]) / PR(z)` (`1.72x-1.84x` for `M=30` Haar draws) reflects the generic doubling of real degrees of freedom of complex vectors (approaching `2.0x` as `M -> infinity`) rather than an error-correction property. `DF-EMB-02` is not part of the C1/C2 falsifier criteria.
3. **Subtlety in `k=1` subspace recovery on `[[4,2,2]]`:** For `[[4,2,2]]`, `k=2` minimal complements `|S^c|=3` yield full `8x8` unitaries (`dim_E = 2, d_L = 4`), whereas `k=1` subspaces have `dim_E * d_L = 4 < 8`, yielding exact partial isometries on the 4D code-erasure support (`max_iso_err = 6.280e-16`) and strictly CPTP Petz maps via kernel completion.
4. **Classical vs quantum control saturation:** Both the unencoded product control (`I(R; S_0) = 2.0` bits, full Bell correlation localized on qubit 0) and the GHZ-dephased control (`I(R; S_q) = 1.0` bit, classical correlation copied to every qubit) exceed `0.99` bits as required, cleanly illustrating the distinction between localized quantum information (`2.0` bits on one carrier), classically copied information (`1.0` bit on every carrier), and holonomically enfolded quantum information (`0.0` bits on `< d` carriers, `2k` bits on `>= n-(d-1)` carriers).

## Provenance

### Every file read during this blind verification
1. `.quarantine` (existence check only via `test -e`; absent)
2. `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/_packets/packet_2026-12-26.md` (SHA-256 `6c10f3f37911f9948ed844fa8fbe5e5c2aa9464fe40d057379ab8bb7eb8e39d8`)
3. `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md` (read strictly to cross-check quoted registry rows `DF-QEC-01`, `DF-EMB-01`, `DF-EMB-02`)

### Contamination check
- Zero forbidden files were listed, inspected, opened, or executed (`VERDICT.md`, `INDEX.md`, `PREDICTIONS.md`, `_packets/brief_*`, pre-existing `q36_bohm/scripts/*`, pre-existing `q36_bohm/results/*`, `q36_bohm.mechanism.json`, other question directories, `v2_2/`, `QCAT_HOLO/`).
- No `VERDICT.md` was created or edited. No FormalGen sealing was run. No git commands were executed.

### Authorship and artifacts written
All code was authored fresh from scratch by this blind verifier:
- Script: `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/scripts/blind_control_2026-12-26/verify_q36_blind.py` (`63511` bytes, SHA-256 `d2ce65012d84c18cdcc6a56e0fa709767f36fbe778b9921dcb6463aaaba0c01d`, 0 non-ASCII bytes)
- Results:
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/results/blind_control_2026-12-26/c1_stabilizer_results.json` (`78918` bytes, SHA-256 `bd9fb559d001c086775098d4b26d6cc3bcd20ecf80d5bf5aa2f63ae8b87bc17e`, 0 non-ASCII bytes)
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/results/blind_control_2026-12-26/c2_haar_page_results.json` (`257404` bytes, SHA-256 `c69f7747d25335574a5345729250025051909160690147b63f68e34674aa034d`, 0 non-ASCII bytes)
  - `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/results/blind_control_2026-12-26/summary.json` (`10850` bytes, SHA-256 `dc6e0cc4895890cb1f16b99a31843f9068a2e62e916f941c120d96cfabaddf7c`, 0 non-ASCII bytes)
- Report: `THOUGHT/LAB/FORMULA/active/v2_3/q36_bohm/_archive/BLIND_REPORT_2026-12-26.md`

### Seeds and parameters
- `MASTER_SEED = 20261226` (spawned via `np.random.SeedSequence(20261226).spawn(6)`)
- `N_HAAR_LOGICAL_STATES = 30` per code/subspace for C1 recovery
- `N_HAAR_ENCODERS = 20` per `n` in `{6, 8}` for C2
- Diagnostic-only out-of-band Monte Carlo check: seed `99999`, 500 draws (in-memory only; not saved into result artifacts)
- Precision: `complex128` throughout; `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`

## Comparison

- Agreement: FULL AGREEMENT (informed primed verdict `VERIFIED`, blind verdict `VERIFIED`; both pass every C1 and C2 criterion and negative control).
- C1 exact match: informed (`max_td=1.25e-16`, `max_I=8.88e-16`, `min_F=0.999999999999999`) and blind (`max_td=3.61e-16`, `max_I=8.88e-16`, `min_F=0.9999999999999989`, `30` Haar states) agree to machine precision on `[[5,1,3]]`, `[[4,2,2]]` (`k=2` and `k=1`), and unencoded product controls (`TD=1.0`, `I=2.0` bits).
- C2 Page scaling & conservation match: informed (`n=8` jump `1.972`, `n=6` jump `1.495`, max Page err `0.0195`/`0.0210`, `max_cons_err<=1.94e-13`) and blind (`n=8` jump `1.976`/`1.971`, `n=6` jump `1.477`/`1.503`, max Page err `0.0234`/`0.0212`, `max_cons_err<=2.67e-15`) agree tightly on independent Haar ensembles, with GHZ-dephased control exact `1.000000` bit.
- Independent convergence on subtleties: both informed (+ Stage 6 refuters) and blind independently identified the `-3/(2^(n+2)*ln 2)` finite-`n` shift in the leading-order Page formula (`-0.0169` bits at `n=6`) and noted that `DF-EMB-02 ~ 1.8x` reflects generic complex-vs-real rank doubling rather than QEC enfolding.
- Protocol takeaway: lab context introduced zero confirmation bias on Q36; independent from-scratch quantum implementations reproduce both the main verification and the exact finite-size methodological caveats.
