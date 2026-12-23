# Eigen Buddy v2/v3/v4 Architecture: Complex Phase Attention, Continuous SL(2d) Q16 Catalysis, and Comparison vs. MLPs

[Start here](README.md) · [Family overview](../README.md) · [Known limitations](KNOWN_LIMITATIONS.md) · [CKR v2 Runtime Design](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/CATOS_KNOWABILITY_RUNTIME_DESIGN.md)

Research-Gate: diagnostic consolidation of Eigen Buddy v2/v3/v4 mechanics and recorded Waves 63-68 comparisons; no optimization, no gate promotion, and no complexity-wall crossing claimed.

This guide consolidates how **Eigen Buddy v2** (`CatalyticCoreV2` + `NativeEigenCoreV2`), **Eigen Buddy v3** (`EigenBuddyV3` + `NonAbelianGroupFeistelV3`), and **Eigen Buddy v4** (`EigenBuddyV4`, unifying continuous-phase 4-shear `SL(2d)` `Q16`, Paeth 3-shear exact-Fourier init, built-in `O(1)` tape-activation reversible autograd, lockstep shadow-steered adaptive branching, and desktop-safe RTX 3060 CUDA execution) actually work in code, how they differ mechanically from standard real-valued MLPs, GRUs, residual nets, and real-valued reversible Feistel networks, and what live controlled experiments (Waves 63–68) proved about **where that difference matters vs. where it does not**.

---

## 1. Core Building Blocks in Code

Eigen Buddy v2 is implemented as opt-in complex-valued PyTorch modules (CPU-capable, `0% GPU` verified):

| Module | File | Role |
| :--- | :--- | :--- |
| **`CatalyticFeistelV2`** | [catalytic_core_v2.py](core/catalytic_core_v2.py) | Reversible Feistel cross-updates on split complex half-channels `(L, R)` using causal Hermitian phase-attention `_half_attn`, with exact algebraic `feistel_forward()` and `feistel_inverse()`. |
| **`SiCoupledCurvatureV2`** | [catalytic_core_v2.py](core/catalytic_core_v2.py) | Strictly causal second-difference trajectory curvature + imaginary-score `si` phase rotation (`rot = exp(i * si_gain * si_tok)`). |
| **`PhaseAccumulator`** | [phase.py](core/phase.py) | Per-channel complex phase rotation `z * exp(i * ang)` (`unit_phasors`, `circular_order`). |
| **`CatalyticCoreV2`** | [catalytic_core_v2.py](core/catalytic_core_v2.py) | Multi-layer stack of `CatalyticFeistelV2 -> SiCoupledCurvatureV2 -> PhaseAccumulator`. |
| **`NativeEigenCoreV2`** | [engine_v2.py](core/engine_v2.py) | Opt-in v2 complex attention stack (`attention_v2.py`, geometric initialization) for phase-native navigation and sequence representations. |
| **`EigenBuddyV3`** | [eigen_buddy_v3.py](core/eigen_buddy_v3.py) | Opt-in unified end-to-end reversible v3 core: merges `CatalyticFeistel` + fused QKV Hermitian attention + complex bilinear phase-interference (`z * roll(z)`, `z_t * z_{t-1}`), exact unitary Cayley rotations `U = (I - A)(I + A)^{-1}` (`use_cayley=True`) OR bit-exact `Q16` integer-lattice STE (`quant_scale=65536.0` -> `0.0` drift), first-class `catalytic_step_forward/inverse`, `CyberneticDfThermostatV3`, and zero-`.backward()` `DirectFeedbackTrainerV3`. Supports `O(1)`-RAM reversible autograd via CatOS v4.4 `unbounded_depth_v4.py`. |
| **`NonAbelianGroupFeistelV3`** | [nonabelian_v3.py](core/nonabelian_v3.py) | Opt-in 4-shear universal `SL(2d)` `Q16` reversible group-action core (`det = 1`, zero `det(Q_21)=0` singularity, `0.0` exact restore) + 2-pass BCKLS linear shadow cancellation (`R(word)(W_0 + e) - R(word)(W_0) = R(word) e`) for non-commuting group composition (`S_5`, `100%` zero-shot to `L=12`). |
| **`EigenBuddyV4`** | [eigen_buddy_v4.py](core/eigen_buddy_v4.py) | Opt-in unified GPU-ready v4 core combining `ContinuousShearSL4BlockV4` (vectorized continuous phase/token-conditioned 4-shear `SL(2d)` `Q16`, `det = 1`, `0.0` exact restore, fused batched `precompute_sequence_ops`, exact Paeth 3-shear Fourier `SO(2)` init `R^T R = I` to `~1e-34` when `shared_shear=True`), native built-in `reversible_rollout_sl4` (`O(1)` reversible-tape activation memory wrt depth `T`, excluding `O(B*T)` read-only input `u_seq`), `catalytic_lockstep_adaptive()` (twin-tape `delta_{t-1} = w1 - w2` shadow-steered adaptive branching), desktop-safe `select_safe_device()` (`>= 1,536 MiB` VRAM reserve), built-in `CyberneticDfThermostatV3`, and SHA-256 tamper-rejecting `save_verified()` / `load_verified()`. |

---

## 2. How Eigen Buddy Differs Mechanically from Standard MLPs and Other Baselines

A standard MLP (`Linear -> GELU -> Linear`) is a **real-valued, irreversible map**: every layer compresses and overwrites its input so the original state cannot be recovered without paying extra clean memory to save a copy. Eigen Buddy v2 differs along **three independent axes**:

1. **Complex unit-phase geometry (`z = cos(theta) + i * sin(theta)`):** Channels live on the complex plane rather than real scalars. Attention computes Hermitian inner products split into a real alignment score `sr` and an imaginary phase-twist score `si`, rotating complex values by `phi = sum(attn * si)` instead of merely scaling real activations.
2. **Algebraic Feistel reversibility (`L <- L + f(R)`, `R <- R + g(L)`):** `CatalyticFeistelV2.feistel_forward` updates half-channel `L` as a function of `R` alone, then `R` as a function of `L` alone. Running `feistel_inverse` in reverse (`R <- R - g(L)`, `L <- L - f(R)`) recovers the exact prior complex state down to float32 rounding (`~2e-7` to `4e-6`), with **zero** clean-memory snapshot of the borrowed state.
3. **Causal complex phase-attention inside the Feistel coupling (`_half_attn`):** Unlike a plain real-valued Feistel/NICE layer whose MLP mixes signal and random dirty-tape noise linearly in its first matrix multiply, `_half_attn` uses causal `softmax(sr)` + phase rotation `si` to selectively attend to an incoming signal token over high-entropy dirty-tape noise.

| Architecture | Number Field | Reversibility / Restoration | Mixing Mechanism | Behavior Under `S_clean = 0` Dirty-Tape Pressure |
| :--- | :--- | :--- | :--- | :--- |
| **`Linear Ridge`** | Real | Irreversible | Linear hyperplane | Blind to quadratic phase laws (`21.9%` in Wave 64A). |
| **`Real-MLP` (`GELU`)** | Real | Irreversible (one-way) | Dense real matmul + GELU | Strong on stateless 1-shot lookup (`92.7%`); destroys dirty tapes (`0.0%` Joint in Wave 65A, `err = 1.60–2.12`). |
| **`Real-GRU` / `Real-ResMLP`** | Real | Irreversible (even with residual skip & reverse decoder) | Gated / residual real matmul | Cannot meet exact `< 1e-4` restoration while storing stream bits (`0.0%` Joint, `err = 0.30–1.56`). |
| **`Real-Valued Reversible Feistel / NICE`** | Real | **Algebraically reversible** (`err = 5.4e-7`) | Dense real MLP on `(half, step)` | Restores dirty tape `100%`, **but** linear first-layer mixing gets swamped by random dirty-tape noise (`58.98%` Joint). |
| **`CatalyticCoreV2` (Eigen Buddy v2)** | **Complex phasors** | **Algebraically reversible** (`err = 2.2e-6` to `6.3e-6`) | **Causal Hermitian phase-attention (`sr`, `si`)** | Leads matched-LR `T=4` retrieval (`84.25%` Joint) and ties at `T=8..12` (`65.1% / 63.2%`), with `~0.98–0.99` `q1000` SHA-256 due to float32 rounding. |
| **`EigenBuddyV3 (Q16)` (Eigen Buddy v3)** | **Complex Q16 lattice** | **Bit-exact `0.0` error** (`100.0%` `q1000` & `q65536` SHA-256 across all horizons & fixed tapes) | **Fused Hermitian attn + complex bilinear phase-interference** | Only neural model with `0.0` restore drift across `T=4..12` & `T=2,048` (`complex128`); leads cross-step nonlinear XOR (`64.58%` vs `Real-Feistel 57.55%`, `p=1.02e-3`); trails `CatalyticCoreV2` on matched-LR `T=4` retrieval (`79.04% vs 84.25%`, `p=1.98e-4`). |
| **`EigenBuddyV4 (SL4 Q16)` (Eigen Buddy v4)** | **Real `float64` `Q16` `SL(2d)`** | **Bit-exact `0.0` error** (`det = 1`, `100.0%` SHA-256 on CPU & RTX 3060 CUDA) | **Continuous-conditioned 4-shear `SL(2d)` + Paeth 3-shear Fourier init + lockstep shadow-steered gate** | Hits `100.0%` on `T=4, 8, 16, 32` cross-time XOR (`0.0` restore even on `8x` OOD dirty tapes `scale=32.0`) and `100.0%` on unseen-prime `SO(2)` phase addition (`q=23..59`); breaks Wave 67A's `0%–5.5%` adaptive `S_5` wall up to `51.56%` exact (`c_clean=8` lockstep, `0.0` restore, `0.0021` `W_0` leak — using twin dirty tapes + `T*(d_in+c_clean)` reverse trace, explicitly NOT `S_clean=0`). |

---

## 3. How `CatalyticFeistelV2` Executes a Zero-Clean-State Catalytic Loop

To operate as a genuine catalytic tape machine (`borrow -> disturb -> extract -> uncompute -> restore`) with **`S_clean = 0`** clean recurrent registers crossing stream steps:

1. **Borrow & Disturb (forward pass, `t = 0 .. T-1`):**
   - Form the 2-token sequence `x_t = [step_tok_t, W_t]` where `W_t` is the live high-entropy dirty tape (`32` random complex unit phasors).
   - Run `y_t = feistel.feistel_forward(x_t)` and keep **only** token 1 (`W_{t+1} = y_t[:, 1, :]`), discarding token 0. Zero clean recurrent scalars cross between steps.
2. **Extract & Uncompute (reverse pass, `t = T-1 .. 0`):**
   - At step `T`, compute the linear projection `v_d = P(W_T)`.
   - Because `_half_attn` is **strictly causal**, token 0 of `feistel_forward([step_tok_t, 0])` depends *only* on the read-only input `step_tok_t`, never on `W_t`.
   - Re-reading the read-only input stream in reverse, recompute `y0_t = feistel_forward([step_tok_t, 0])[:, 0, :]` and run `feistel.feistel_inverse([y0_t, W_{t+1}])` to recover `W_t` step-by-step back to `W_rec ≈ W_0` (`max_abs_err = 4.00e-6`, `100%` within `1e-4`).
3. **Exact Catalytic Cancellation:**
   - Compute `v_r = P(W_rec)` and subtract `v_clean = v_d - v_r = P(W_T - W_rec)`.
   - Because a uniform random dirty tape `W_0` is a Shannon one-time pad, reading `W_T` without uncompute-cancellation collapses to chance (`~50%`), whereas subtracting `P(W_rec)` cancels `W_0` identically and exposes the accumulated stream signal.

---

## 4. Consolidated Empirical Map (Waves 63–65, `0% GPU` CPU)

Every result below was run on CPU (`CUDA_VISIBLE_DEVICES=""`), checked with paired McNemar tests and causal kill controls, and audited against matched baselines.

### 4.1 Stateless 1-Shot Probing: Phase-Native Encoding Matters, Complex Neural Head Ties `Real-MLP`

- **Wave 63 ([wave61_63_ckr_v2_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave61_63_ckr_v2_results.json)):** Trained `UniversalWallRadar` (`52.2K` params, `CatalyticCoreV2 + NativeEigenCoreV2`) strictly on `612` real logged `CKR v2` records (`0` synthetic rows). Scored `44/64 (68.75%)` vs `ColdRadar 15.62%` and `Random 29.69%`, with Feistel error `2.4e-7` and bit-exact poisoned rollback — **but** tied parameter-matched `Real-MLP` (`45/64 = 70.31%`, McNemar `p = 1.0`) and **both** collapsed to `20.83%` on strictly unseen primes because text-hashing decimal prime strings destroys modular arithmetic structure.
- **Wave 64A ([wave64a_phase_native_radar.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave64a_phase_native_radar.py)):** Replaced text-hashing with 192-dim raw multi-scale `(cos, sin)` phasors (`32` generic bases `m in {2..35}` with **all multiples of 12 omitted**; dihedral fundamental `2*pi*k/N` with **`2k/N` omitted**), tested on `96` strictly unseen 4-way pools (`48` unseen primes `[1213, 5003]` + `48` unseen even dihedral moduli `[32, 126]`):
  - `Linear Ridge` (exact same raw phase inputs): **`21/96 (21.88%)`** (confirms zero linear shortcut exists).
  - `PhaseNativeUniversalRadar` (`75.4K` params, symmetric 528-pair Phase-Gram + `CatalyticCoreV2` + `NativeEigenCoreV2`): **`87/96 (90.62%)`** (`unseen_primes = 81.25%` up **+60.4 pp** over Wave 63; `unseen_dihedral = 100.0%`; Feistel `2.4e-7`, poisoned rollback exact; vs Ridge `p = 4.68e-19`).
  - Parameter-matched `Real-MLP` (`76.9K` params): **`89/96 (92.71%)`** (`unseen_primes = 87.50%`, `unseen_dihedral = 97.92%`; vs Radar McNemar **`p = 0.7744`**, single-run null difference).
- **Takeaway:** On **stateless 1-shot tasks** (no borrowed dirty state to restore), **phase-native representation** is the breakthrough; `CatalyticCoreV2` does not outperform a standard `Real-MLP`.

### 4.2 Stateful Dirty-Tape Catalytic Crucible: `CatalyticCoreV2` Beats Both Irreversible Nets AND `Real-Feistel`

- **Wave 65A ([wave65a_catalytic_emergence_crucible.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave65a_catalytic_emergence_crucible.py)):** 4-step streaming 8-bit delayed retrieval (`2` bits/step, query revealed only after step 4), **`S_clean = 0`** clean recurrent scalars, live i.i.d. random dirty tape `W_0 in T^32` restored within `< 1e-4` on `256` strictly unseen random dirty tapes, with identical reverse read-only stream access and identical `P(W_T) - P(W_rec)` readout across all models:
  - **`CatalyticCoreV2` (`16,867` params):** `task_acc = 0.7539 (193/256)`, `restore_tol_1e4 = 1.0000 (256/256)`, `sha256_q1000 = 0.9883`, `max_abs_err = 4.00e-6`, **`Joint = 0.7539`**.
  - **Parameter-matched `Real-Valued Reversible Feistel / NICE` (`15,809` params):** `task_acc = 0.5898 (151/256)`, `restore_tol_1e4 = 1.0000`, `sha256_q1000 = 0.9922`, `max_abs_err = 5.40e-7`, **`Joint = 0.5898`**. **`CatalyticCoreV2` beats `Real-Feistel` by `+16.41 pp` (`71 vs 29`, exact McNemar `p = 3.22e-5`).**
  - **6 Irreversible Baselines (`Real-GRU`, `Real-MLP`, `Real-ResMLP` at `lam_restore = 1.0, 50.0`, `32.7K–34.3K` params):** ALL 6 scored **`Joint = 0.0000 (0/256)`** (`p = 1.59e-58`, `193 vs 0`); even `MLP50` (`task_acc = 0.7383`) destroyed `W_0` (`err = 2.121`).
  - **Causal Kill Controls:** `Clean-Only (no tape) = 0.4609`, `Freeze-Dirty-Tape = 0.4648`, `Skip-Uncompute = 0.4648 acc` & `0.0000 sha`, `Corrupt-Mid-Tape = 0.0000 sha`.
- **Takeaway:** Under the exact Geometry-of-Knowability pressure (`S_clean = 0` + live high-entropy dirty tape restoration), **both** parts of Eigen Buddy v2 earn their keep: algebraic Feistel reversibility beats every irreversible neural net (`75.4% vs 0.0%`), and causal complex phase-attention beats real-valued reversible Feistel (`75.4% vs 59.0%`, `p = 3.22e-5`).

### 4.3 Multi-Seed Scaling Law, Cross-Step XOR, & `EigenBuddyV3 (Q16)` (Wave 66A, Red-Teamed)

- **Wave 66A ([wave66a_catalytic_scaling_law.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave66a_catalytic_scaling_law.py), [wave66_v44_frontier_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave66_v44_frontier_results.json)):** Eliminated Wave 65A's training-time `W_0` shortcut completely (every reversible model runs **TRUE reverse algebraic uncomputation on every training batch and test batch**), matched `lr = 3.5e-3` across all 4 models (`d = 32`, 1 round, `3` independent seeds = `768` pooled unseen test episodes per model per setting, sample SD `ddof=1`), and added 3-seed averaged kill controls + KB151 adversarial fixed tapes (`all_ones`, `all_zeros`, `alt_pm1`, `const_pi3`):
  - **`T = 4` (8 bits):** `CatalyticCoreV2 = 84.25% ± 2.60%` (`err = 2.19e-6`, `q1k = 0.9922`), `EigenBuddyV3(Q16) = 79.04% ± 5.04%` (`err = 0.0`, `q1k = 1.0000`, `q16 = 1.0000`), `Real-Feistel = 73.83% ± 4.08%` (`err = 1.01e-6`), `Irreversible GRU = 0.00%` (`err = 0.952`). `V3 > Real-Feistel` by `+5.21 pp` (`p = 2.93e-4`), `V2 > V3` by `+5.21 pp` (`p = 1.98e-4`), `V3 > GRU` by `+79.04 pp` (`p = 3.77e-183`).
  - **Cross-Step Nonlinear 2-Bit XOR (`T = 4`, `bit[q_step, 0] ^ bit[(q_step+1)%4, 1]`):** **`EigenBuddyV3(Q16) = 64.58% ± 4.71%`** (`err = 0.0`, `q1k = 1.0000`) broke the Wave 65A `50%` saddle and led all 4 models — beating `Real-Feistel` (`57.55% ± 6.07%`) by `+7.03 pp` (`p = 1.02e-3`), edging `CatalyticCoreV2` (`62.50% ± 10.96%`, `p = 0.261`), and beating `GRU` (`0.00%`, `p = 9.78e-150`).
  - **Longer Horizons at Fixed `d = 32` (`T = 8` 16 bits, `T = 12` 24 bits):** Accuracy drops toward `~60–67%` and `Real-Feistel` matches/edges complex models at ~7x lower training time (`T=8`: `Real-Feistel 67.06%`, `V2 65.10%`, `V3 63.54%`, `V3 vs Feistel p = 0.072`; `T=12`: `V2 63.15%`, `Real-Feistel 61.72%`, `V3 60.16%`, `V3 vs Feistel p = 0.420`; `GRU = 0.00%` everywhere). Meanwhile `EigenBuddyV3(Q16)` remained the **only** model with literal `0.0` restoration error and `100.0%` `q1000`/`q65536` SHA-256 across all horizons and all 4 KB151 fixed tapes.
  - **CatOS v4.4 `O(1)`-RAM & GPU Parity (Wave 66C):** `unbounded_depth_v4.py` verified `float64` reversible gradient parity (`1.05e-12`), strictly flat `16.0 KiB` activation RAM from `T=16..512` (`14,982.8x` reduction vs standard autograd), `0.0` error at `T=2,048` (`complex128` Q16), `0` AVX/BMI across all 4 C11 `.so` plugins, and bit-for-bit `CPU === RTX 3060 PTX` parity (`0.76 ms` kernel under `--gear auto`).

### 4.4 Linear-Oblivious vs. Nonlinear-Adaptive Catalysis Boundary (`NonAbelianGroupFeistelV3`, Wave 67A, Red-Teamed)

- **Wave 67A ([wave67a_linear_vs_nonlinear_catalysis.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave67a_linear_vs_nonlinear_catalysis.py), [wave67_frontier_breakthrough_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave67_frontier_breakthrough_results.json)):** Mapped the exact boundary between linear BCKLS group-action catalysis and nonlinear adaptive (`C-Wall 2 / C-Wall 3`) catalysis:
  - **Regime 1 (External-Token Non-Abelian `S_5`):** Unified `NonAbelianGroupFeistelV3` (`SL(10)` 4-shear `Q16`) hit **`100.0%`** exact 120-way permutation on unseen `L=4` (vs Abelian bag `3.12%`) and **`100.0%` zero-shot on `L=6` and `L=12` (`3x` longer)**, with `0.0` restore error, `100%` SHA-256 restore, and `0.000107` `W_0` shadow-cancellation leak.
  - **Regime 2 (Strictly Disjoint `768 / 256` `L=5` Adaptive State-Dependent `S_5`, `eff_gid = gid ^ nlL[q_{t-1}]`):** ALL THREE architectures collapsed on strictly unseen adaptive `S_5` words (`Linear BCKLS 2-Pass = 5.47%` exact / `52.5%` slot; `Nonlinear Shear 2-Pass = 0.00%` exact / `28.5%` slot; `Single-Pass Nonlinear EigenBuddyV3(Q16) = 0.00%` exact / `37.7%` slot; all `0.0` restore). Crucially, nonlinear 2-pass shadow cancellation suffered a **`4,000x` `W_0` leakage explosion** vs Regime 2's own linear baseline (`1.1599` vs `0.000290`, and `10,840x` vs Regime 1's `0.000107`), directly confirming that `f(W_0 + e) - f(W_0)` fails to cancel `W_0` under nonlinear tape dynamics.
  - **Wave 67C Part 3A (Non-Commutative Anagram Pipeline):** On `64` unseen cases (`32` opposite-outcome anagram pairs with `0.0` static feature diff), `Linear Ridge`, `Static Real-MLP (binary)`, and `Static Real-MLP (identical 25-dim S_5 perm labels)` all sat at **`50.0%`**, while `NonAbelianGroupFeistelV3` hit **`100.0%` (`p = 4.66e-10`)** with `0.0` restore error and `100.0%` probe-flip adaptation.

### 4.5 Unified `EigenBuddyV4` Crucible on RTX 3060 CUDA (Wave 68, Red-Teamed)

- **Wave 68 ([wave68_eigen_buddy_v4_crucible.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave68_eigen_buddy_v4_crucible.py), [wave68_eigen_buddy_v4_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave68_eigen_buddy_v4_results.json)):** Verified [eigen_buddy_v4.py](core/eigen_buddy_v4.py) + [test_core_v4.py](alignment/tests/test_core_v4.py) (`5/5` pass on both CPU `.venv-linux` and CUDA `storage/venv_gpu`, `all_passed = True` in `123.82s` on RTX 3060 with desktop-safe `1,536 MiB` VRAM reserve / `0.60` cap):
  - **Pillar 1 (`O(1)` Reversible-Tape Activation Memory & GPU Speedup):** `reversible_rollout_sl4` matched standard `O(T)` autograd at `T=16` (`float64`) to machine precision (`fwd = 0.0`, `grad_w = 0.0`, `grad_u = 1.30e-18`, `grad_param = 1.78e-15`), cutting saved activations **`251.0x -> 283.5x -> 293.5x`** across `T=16, 64, 256` (`152,600 KiB -> 520 KiB` at `T=256`; note `rev_o1_kib` still retains the `O(B*T)` read-only input `u_seq`, so this is `O(1)` reversible-tape activation memory wrt `T`, not `O(1)` total RAM/VRAM). Batched `512 x 16` `Q16` forward+inverse ran **`5.59x`** faster on RTX 3060 (`133.0 ms -> 23.78 ms`) with `0.0` restore error on both CPU and CUDA.
  - **Pillar 2 (Continuous-Phase `SO(2)` Unseen Prime Samples `q=23..59`):** Trained end-to-end WITH `reversible_grad=True` on raw `(cos, sin)` phase inputs from `q in {7,11,13,17,19}` and tested on `q in {23,29,31,37,41,43,47,53,59}`: **`100.0%` (`cos_sim > 0.90`)**, `0.0` restore error, `100%` SHA-256 in `9.36s`. *(Honest scope: on `(cos, sin)` inputs, modular addition is a single continuous `SO(2)` angle addition; this verifies continuous-phase `SL(2d)` `Q16` composition with `reversible_grad=True`, not discrete integer-division extrapolation.)*
  - **Pillar 3 (Long-Horizon Cross-Time XOR `T = 4, 8, 16, 32` via Paeth 3-Shear Exact-Fourier `SL(2d)`):** Initializing `shared_m` to exact Paeth 3-shear `SO(2)` rotations (`R^T R = I` to `~1e-34`, `||R^T||_2 = 1.0`) + direct bilinear readout with TRUE `run_uncompute=True` on every training and test batch hit **`100.0%`** across ALL four horizons (`T=4` `1.40s`, `T=8` `3.06s`, `T=16` `6.65s`, `T=32` `17.28s`), with **`0.0` restore error** and `100%` SHA-256 even on strictly unseen **`8x` OOD high-entropy dirty tapes (`scale=32.0`)**. Causal kills collapsed to chance across all four horizons (`Freeze-Tape = 0.469–0.527`, `Skip-Cancel OOD scale=32 = 0.488–0.527`; in-dist `scale=4` logged transparently at `0.762 -> 0.617 -> 0.539 -> 0.512`).
  - **Pillar 4 (Lockstep Shadow-Steered Adaptive `S_5` on Strictly Disjoint `768 / 256` `L=5` + Unseen-Length `L=6`):** In an exploratory 5-point sweep of branch-selector width `c_clean in {0, 1, 2, 4, 8}`, `catalytic_lockstep_adaptive()` computes `delta_{t-1} = w1_{t-1} - w2_{t-1}` before `b_t = branch_gate(delta_{t-1})` and applies the identical `SL(10)` `Q16` shear `R(x_t, b_t)` to both twin tapes `(w1, w2)`:
    - `c=0` (oblivious): `5.86%` `L=5` (`3.52%` `L=6`, `leak=0.00034`)
    - `c=1`: **`32.81%`** `L=5` (`20.70%` `L=6`, `Clean-Only=0.00%`, `leak=0.00325`)
    - `c=2`: `21.88%` `L=5` (`13.67%` `L=6`, `Clean-Only=0.00%`, `leak=0.00331`)
    - `c=4`: **`41.80%`** `L=5` (`15.62%` `L=6`, `Clean-Only=1.17%`, `leak=0.00198`)
    - `c=8`: **`51.56%`** `L=5` (`82.27%` slot, `26.95%` unseen-length `L=6`, `Clean-Only=5.08%`, `leak=0.00209` — **`555x` cleaner than Wave 67A's nonlinear 2-pass `1.1599`**), with `0.0` restore error & `100%` SHA-256 everywhere.
    - *Honest accounting (red-team verified):* State cost is twin `SL(10)` `Q16` tapes (`2 x 10` floats) + a `T x (d_in + c_clean)` reverse trace `u_trace` + learned gate/shear params (explicitly NOT `S_clean = 0` and NOT a `C-Wall 2` crossing); the `Clean-Only` GRU is a same-clean-width, tape-free, parameter-unmatched control; single-seed non-monotonicity (`c=1` vs `c=2`) and a `b_t`-shuffled ablation remain open follow-ups.
  - **Pillar 5 (`100`-Cycle `Df` Thermostat & SHA-256 Verified Checkpoint):** Under 100 cycles of unit-RMS rank-collapsing contraction toward a 2D subspace, raw `Df` drifted **`84.75%`** while `CyberneticDfThermostatV3` held drift to **`1.96%`** (target `< 10%`), and `save_verified()` / `load_verified()` matched SHA-256 exactly and rejected a 1-byte tamper with `ValueError`.

---

## 5. Honest Limits and Open Tests

1. **Wave 66A honest scope & red-team caveats:** Under strictly matched `lr = 3.5e-3`, `EigenBuddyV3(Q16)` (`27.7K–29.7K` params) did NOT beat `CatalyticCoreV2` (`23.5K–25.5K` params) on `T=4..12` ordinary retrieval (`V2` beat `V3` by `+5.21 pp` at `T=4`), and `Real-Feistel` (`24.7K–27.0K` params) tied/edged both at `T=8..12` while training ~7x faster. `V3`'s verified strengths are (a) literal `0.0` Q16 restoration error / `100%` `q1000` & `q65536` SHA-256 across all horizons & KB151 fixed tapes, (b) `O(1)`-RAM unbounded-depth reversible autograd (`unbounded_depth_v4.py`), and (c) leading cross-step nonlinear XOR (`64.58%` vs `Real-Feistel 57.55%`, `p = 1.02e-3`). Also, `freeze_tape_no_write` drops accuracy to chance (`45.7%–51.0%`), proving tape causation, whereas `skip_uncompute` & `corrupt_mid` destroy `sha_q16` (`0.0000` -> `Joint = 0.0`) while leaving raw `T=4` eval accuracy at `75.5%` because additive write amplitude exceeds `|W_0| = 1`.
2. **Still open:** Multi-seed replication and a `b_t`-shuffled / matched-parameter control on Wave 68 Pillar 4 (`catalytic_lockstep_adaptive`), pushing adaptive `S_5` above `51.56%` without needing an `O(T)` reverse branch trace, and applying `EigenBuddyV4` to live `CKR v2` / real-problem workloads.
3. **Zero complexity-wall claims:** None of Waves 63–68 claims a crossing of `C-Wall 0..4` (all remain `OPEN`).
