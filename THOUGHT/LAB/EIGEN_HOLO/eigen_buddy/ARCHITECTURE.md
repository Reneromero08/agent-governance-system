# Eigen Buddy v2 Architecture: Complex Phase Attention, Reversible Feistel Catalysis, and Comparison vs. MLPs

[Start here](README.md) · [Family overview](../README.md) · [Known limitations](KNOWN_LIMITATIONS.md) · [CKR v2 Runtime Design](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/CATOS_KNOWABILITY_RUNTIME_DESIGN.md)

Research-Gate: diagnostic consolidation of Eigen Buddy v2 mechanics and recorded Waves 63-65 comparisons; no optimization, no gate promotion, and no complexity-wall crossing claimed.

This guide consolidates how **Eigen Buddy v2** (`CatalyticCoreV2` + `NativeEigenCoreV2`) actually works in code, how it differs mechanically from standard real-valued MLPs, GRUs, residual nets, and real-valued reversible Feistel networks, and what live controlled experiments (Waves 63–65) proved about **where that difference matters vs. where it does not**.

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
| **`CatalyticCoreV2` (Eigen Buddy v2)** | **Complex phasors** | **Algebraically reversible** (`err = 4.0e-6`) | **Causal Hermitian phase-attention (`sr`, `si`)** | Restores dirty tape `100%` **and** isolates signal from dirty noise (`75.39%` Joint, `+16.4 pp` over `Real-Feistel`, `p = 3.22e-5`). |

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

---

## 5. Honest Limits and Open Tests

1. **Wave 65A scope:** Single-seed run on 8-bit delayed retrieval (`75.39%`, not `100%`). During forward training, both `CatalyticCoreV2` and `Real-Feistel` used `W_0` directly as `W_rec` for CPU speed while running full reverse algebraic uncomputation without `W_0` on all `256` test episodes; both share the identical training shortcut and analytic invertibility, so the `+16.4 pp` gap (`p = 3.22e-5`) isolates complex phase-attention over real Feistel mixing.
2. **Still open:** Multi-seed sweeps, harder nonlinear streaming tasks (e.g., 2-bit XOR / $S_5$ composition where Wave 65A initially hit a gradient saddle point), longer horizons (`T = 8..16`), and scaling `CatalyticCoreV2` on high-volume real `CKR v2` Wall-2 trajectories.
3. **Zero complexity-wall claims:** None of Waves 63–65 claims a crossing of `C-Wall 0..4` (all remain `OPEN`).
