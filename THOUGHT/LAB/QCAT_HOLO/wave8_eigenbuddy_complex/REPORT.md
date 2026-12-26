# Wave 8 Blind Spot 1: Active `EigenBuddyV4` Complex-Plane & Weyl Harmonic Benchmark

**Date:** 2026-12-26 (UTC)
**Directory:** `THOUGHT/LAB/QCAT_HOLO/wave8_eigenbuddy_complex/`
**Environment:** CPU-only PyTorch `2.13.0+cpu` (`cuda = False` in `.venv-linux/bin/python`), 5 parallel spawn worker processes (`torch.set_num_threads(1)` per worker)
**Source Modules Used Directly (Read-Only, Zero Edits):**
- `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py` (`EigenBuddyV4`, `ContinuousShearSL4BlockV4`, `PhaseQueryAttentionReadoutV4`)
- `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/phase.py` (`circular_order`)
- `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/nonabelian_v3.py` (`Q16_SCALE`, `ste_quantize_q16`)
- QCH Weyl-Heisenberg `Z_q` shift/clock operator family (`THOUGHT/LAB/QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_suite.py`)

---

## 1. Executive Verdict

**Honest Bottom Line: Mixed architectural result, NEGATIVE on uniquely complex-plane computational necessity.**

Running the actual `EigenBuddyV4` codebase across 5 seeds with strictly parameter-matched controls (`D_8` spread `2.79%`, `KV` spread `0.66%`), identical AdamW/CosineAnnealingLR budgets, anti-bias real-twin ablations, and full-rank (`N = 256`, zero truncation) Hermitian Gram audits vs 50 amplitude-matched random-phase nulls yields four crisp findings:

1. **What `ebv4_complex_Ud` (`U(d)` `analytic_2x2` + `PhaseQueryAttentionReadoutV4`) WON:**
   - **Exact `float32` Q16 dirty-tape reversibility (`5/5` seeds, `max_abs_err = 0.0`, `sha256_exact_rate = 1.0` on BOTH tasks).** By contrast, the real `ebv4_real_SL2d` mode broke `float32` Q16 restoration (`2/5` seeds passed, worst `max_abs_err = 3.7082`, min SHA-256 `0.0`) on the exact 3 `D_8` seeds where it hit `100.0%` accuracy.
   - **On `KV_associative_recall` (`M=8` ID / `M=12` OOD, `use_translation=True`), `ebv4_complex_Ud` beat every non-GRU control `5/5` seeds:** vs `ebv4_real_SL2d` (`+0.0465` ID, `+0.0586` OOD), vs `real_O2d_cayley` (`+0.1121` ID, `+0.0711` OOD), and vs `ebv4_complex_Ud_weyl` (`+0.1207` ID, `+0.0731` OOD), and generalized above the last-pair heuristic (`non_last_pos = 0.2522` vs chance `0.1250`), tying `nn_gru` on `M=12` OOD (`0.2062` vs `0.2047`, `3W/0T/2L`).
   - Exact algebraic Weyl-Heisenberg commutator and Q16 Paeth 3-shear reversibility verified to `1.71e-15` (`Z_12`) and `2.43e-15` (`Z_16`) phase error, `0.0` restore error, and `5/5` post-train dirty-tape SHA-256 passes.

2. **What `ebv4_complex_Ud` LOST:**
   - **On `D8_word_problem` (`L=16` ID / `L=24` OOD, `use_translation=False`), the real `EigenBuddyV4` `SL(2d)` mode CRUSHED `U(12)`:** `0.6402 +/- 0.4927` vs `0.3117 +/- 0.3965` ID (`3/5` seeds at `1.000` vs `1/5` seed at `1.000`) and `0.6281 +/- 0.5084` vs `0.0914 +/- 0.0812` OOD (`1.000, 0.998, 1.000` vs `0.227` on the single `1.000` ID `U(12)` seed), while running **`10.9x` faster** (`15.5s` vs `169.0s` per seed). Standard `nn_gru` also beat `U(12)` on `D_8` OOD (`0.2559` vs `0.0914`, `4W/0T/1L`) and tied ID (`0.3168` vs `0.3117`, **`40.2x` faster**: `4.2s` vs `169.0s`).
   - **On `KV_associative_recall`, `nn_gru` edged out `ebv4_complex_Ud` on ID** (`0.2660` vs `0.2520`, `4W/0T/1L`, **`18.9x` faster**: `5.6s` vs `106.1s`). Absolute accuracy stayed low (`0.25-0.27` ID, `0.20-0.21` OOD) across all models under `c_clean = 0` and `~5.5k` params.

3. **Active QCH Weyl-Heisenberg `W_{1, beta(x_t)}` modulation LOST badly on both tasks:**
   - Adding task-agnostic cyclic shift `X_q^1` + learned clock `Z_q^{beta(x_t)}` (`+17` params) collapsed learning on `D_8` (`0.0773` ID, `0.0633` OOD; `0/5` seeds above chance `0.0625`) and on `KV` (`0.1313` ID, `0.1332` OOD; `0/5` vs `U(12)`). Exact unitary reversibility holds, but fixed per-step cyclic shift breaks the optimization geometry on both benchmarks.

4. **Anti-bias controls FALSIFIED uniquely-complex interpretations of phase-scramble collapse, `si_gain`, and Hermitian Gram concentration:**
   - **Polar scrambling (`z -> |z| * exp(i * phi_rand)`) and sign-flip (`[a, -b]`) collapsed trained REAL models just as hard as `U(12)`:** `ebv4_real_SL2d` on `D_8` dropped `+0.5745` (`+0.9305, +0.9352, +0.9240` on its three `1.000` seeds) under `half_polar_scramble_ctrl` vs `+0.2397` (`+0.9109` on seed `201`) for `U(12)`. On `KV`, `nn_gru` dropped `+0.1420` vs `+0.1315` for `U(12)`.
   - **Zeroing `PhaseQueryAttentionReadoutV4`'s imaginary phase-twist (`si_gain = 0`) did ZERO harm:** `0.0000` drop on `D_8` seed `201` (`1.000` ID), `+0.0090 +/- 0.0138` 5-seed mean on `D_8`, and **`-0.0176 +/- 0.0084` on `KV`** (zeroing `si_gain` *improved* `KV` accuracy by `+1.76 pp`).
   - **Full-rank Hermitian Gram concentration (`DF-EMB-01`, `NABLA_S-EMB-01`, `im_gram_frac` vs 50 random-phase nulls) occurred whenever ANY model learned, including pure real models:** `U(12)` achieved `5/5` seeds `p < 0.02` on `DF_EMB_01_H` (ratio `0.683` `D_8`, `0.869` `KV`), yet `ebv4_real_SL2d` (`D_8` ratio `0.588`, `5/5`) and `nn_gru` (`KV` ratio `0.543`, `5/5`) were **even more concentrated** under the same pseudo-complex pairing `Z = h_1 + i h_2`. Non-learning models (`U(12)+Weyl` on `D_8`, `O(14)` on both tasks) sat right at `ratio = 1.000` (`0/5` `p < 0.02`). `realification_ratio_ReIm_over_Re` was strictly below random-phase null (`0.625-0.952`), not inflated above it, and `circular_order_Z` showed no consistent elevation above null (`0-2/5` seeds).

---

## 2. Verbatim Command, Exit Code & Pre-Checks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-linux/bin/python THOUGHT/LAB/QCAT_HOLO/wave8_eigenbuddy_complex/run_eigenbuddy_complex_benchmark.py --workers 5 --out THOUGHT/LAB/QCAT_HOLO/wave8_eigenbuddy_complex/results/eigenbuddy_complex_benchmark.json
```

- **Exit code:** `0`
- **Total wall-clock runtime:** `675.298s` (`11m30s` total across 5 parallel CPU workers)
- **Receipt JSON:** [eigenbuddy_complex_benchmark.json](results/eigenbuddy_complex_benchmark.json)
- **Quarantine check:** `.quarantine` absent (`NO_QUARANTINE`).
- **Pre-run sanity checks (all passed inside script before training):**
  - `Weyl Z_12` commutator phase err: `1.710e-15`, Q16 Paeth restore err: `0.0` (`passed = true`)
  - `Weyl Z_16` commutator phase err: `2.433e-15`, Q16 Paeth restore err: `0.0` (`passed = true`)
  - `w0 = 0` single-pass vs full `catalytic_2pass` max abs diff: `ebv4_complex_Ud = 0.0`, `ebv4_complex_Ud_weyl = 0.0`, `ebv4_real_SL2d = 0.0`
- **Pre-run pilot diagnostic note (why Benchmark 1 uses `D_8` rather than `S_4`):** A 1-seed pilot (`1536` train, `50` epochs) on `S_4` (order `24`, `L=16`, chance `0.042`) left all 4 tested models near chance (`U(12)` `tr=0.163, te=0.027`; 2-layer `U(8)` `tr=0.149, te=0.064`; `SL(16)` `tr=0.323, te=0.055`; `GRU(36)` `tr=0.330, te=0.033`). On `D_8`, enabling `use_translation=True` on `U(8)` collapsed learning (`tr=0.180, te=0.059` vs `1.000/1.000` with `use_translation=False`), so all 4 group-action models use `use_translation=False` on `D_8` and `use_translation=True` on `KV` (where `noTr` dropped OOD from `0.354` to `0.221` in pilot `K=12, V=4`).

---

## 3. Protocol & Exact Parameter Counts

- **Optimizer & schedule (identical across all models & seeds):** `AdamW(lr=5e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `batch_size=128`, `grad_clip=1.0`, `dtype=torch.float32`, `quant_scale=65536.0` (Q16) for all 3 `EigenBuddyV4` variants.
- **Seeds:** `5` independent model/batch seeds `[101, 201, 301, 401, 501]`; fixed disjoint data seeds (`D_8`: `202601`, `KV`: `202602`).
- **Task 1 (`D8_word_problem`):** Dihedral group `D_8` of the regular octagon (order `16`, non-abelian `r*s != s*r`), 4 discrete generators `{r, r^-1, s, id}`, `use_translation=False`, `n_train=1536`, `n_test=512` (`L=16`), `n_ood=512` (`L=24`), `epochs=100`, class balance train `[73, 115]`, test `[18, 44]`, chance `0.0625`. Zero train/test word overlap asserted.
- **Task 2 (`KV_associative_recall`):** `K=16` keys, `V=8` values, query separator token (vocab `25`), `use_translation=True`, `n_train=2048` (`M=8, L=18`), `n_test=512` (`M=8, L=18`), `n_ood=512` (`M=12, L=26`), `epochs=80`, class balance train `[224, 277]`, test `[53, 77]`, chance `0.1250`, last-pair heuristic `0.23438` (ID) / `0.19792` (OOD). Zero train/test overlap asserted.

| Model | `D_8` Params | `KV` Params | Architecture Details |
|---|---:|---:|---|
| `ebv4_complex_Ud` | `3,523` | `5,483` | Actual `EigenBuddyV4(unitary_cayley=True, unitary_mode="analytic_2x2", use_phase_attn=True, n_layers=1, c_clean=0)` (`d_half=12`) |
| `ebv4_complex_Ud_weyl` | `3,540` | `5,500` | Same `EigenBuddyV4` `U(12)` + per-step Weyl-Heisenberg `W_{1, beta(x_t)}` with exact Q16 Paeth 3-shear conjugate inverse (`+17` params) |
| `ebv4_real_SL2d` | `3,533` | `5,475` | Actual `EigenBuddyV4(unitary_cayley=False, use_phase_attn=False, n_layers=1, c_clean=0)` (`d_half=6`) + `RealQueryAttentionReadout` |
| `real_O2d_cayley` | `3,444` | `5,495` | Exact real orthogonal `SO(14)` Cayley RNN (`d_half=7`) + `RealQueryAttentionReadout` |
| `nn_gru` | `3,488` | `5,464` | Standard PyTorch `nn.GRU` (`hidden_dim=24` on `D_8`, `32` on `KV`) + `nn.Linear` |
| **Max/Min Spread** | **`2.79%`** | **`0.66%`** | **Well below `<= 5%` requirement** |

---

## 4. Main Accuracy Results (5 Seeds)

### 4.1 `D8_word_problem` (`L=16` ID, `L=24` OOD, chance `0.0625`, `use_translation=False`)

| Model | Train (mean +/- std) | Test `L=16` (mean +/- std) | Per-Seed Test `[101, 201, 301, 401, 501]` | OOD `L=24` (mean +/- std) | Per-Seed OOD | Time/Seed | Q16 Rev (`0.0` / `1.0` SHA) |
|---|---:|---:|---|---:|---|---:|---|
| `ebv4_complex_Ud` | `0.4578 +/- 0.3215` | `0.3117 +/- 0.3965` | `[0.141, 1.000, 0.076, 0.295, 0.047]` | `0.0914 +/- 0.0812` | `[0.100, 0.227, 0.057, 0.016, 0.059]` | `169.0s` | **`5/5`** (cancel err `1.68e-4`) |
| `ebv4_complex_Ud_weyl` | `0.1328 +/- 0.0121` | `0.0773 +/- 0.0134` | `[0.059, 0.082, 0.070, 0.094, 0.082]` | `0.0633 +/- 0.0132` | `[0.055, 0.049, 0.076, 0.059, 0.078]` | `76.8s` | **`5/5`** (cancel err `2.29e-4`) |
| `ebv4_real_SL2d` | `0.7303 +/- 0.3693` | **`0.6402 +/- 0.4927`** | `[0.111, 0.090, 1.000, 1.000, 1.000]` | **`0.6281 +/- 0.5084`** | `[0.082, 0.061, 1.000, 0.998, 1.000]` | `15.5s` | **`2/5`** (worst err `3.7082`, min SHA `0.0`) |
| `real_O2d_cayley` | `0.2898 +/- 0.0109` | `0.0656 +/- 0.0114` | `[0.072, 0.066, 0.059, 0.080, 0.051]` | `0.0555 +/- 0.0124` | `[0.061, 0.039, 0.047, 0.061, 0.070]` | `31.9s` | N/A |
| `nn_gru` | `0.6194 +/- 0.1639` | `0.3168 +/- 0.2419` | `[0.602, 0.072, 0.057, 0.400, 0.453]` | `0.2559 +/- 0.1783` | `[0.447, 0.057, 0.076, 0.328, 0.371]` | **`4.2s`** | N/A |

**Pairwise vs `ebv4_complex_Ud` (`D_8`):**
- vs `ebv4_complex_Ud_weyl`: Test `+0.2344` (`4W/0T/1L`), OOD `+0.0281` (`2W/0T/3L`)
- vs `ebv4_real_SL2d`: Test **`-0.3285`** (`2W/0T/3L`), OOD **`-0.5367`** (`2W/0T/3L`)
- vs `real_O2d_cayley`: Test `+0.2461` (`4W/0T/1L`), OOD `+0.0359` (`3W/0T/2L`)
- vs `nn_gru`: Test `-0.0051` (`2W/0T/3L`), OOD **`-0.1645`** (`1W/0T/4L`)

**Note on `ebv4_real_SL2d` Q16 failure on `D_8`:** `ebv4_real_SL2d` passed Q16 restoration (`0.0` err, `1.0` SHA-256) on the 2 non-converged seeds (`101, 201`) and failed on the 3 converged `100%` seeds (`301, 401, 501`), yielding worst restore error `3.7082`, min SHA-256 `0.0`, and shadow cancel error `0.0119` under `float32` Q16. Both `U(12)` models preserved exact `0.0` restore and `1.0` SHA-256 on all `5/5` seeds (with small `1.68e-4` to `2.29e-4` shadow-cancellation delta error across random `W_0`).

### 4.2 `KV_associative_recall` (`M=8` ID, `M=12` OOD, chance `0.1250`, last-pair heuristic `0.2344` ID / `0.1979` OOD, `use_translation=True`)

| Model | Train (mean +/- std) | Test `M=8` (mean +/- std) | Per-Seed Test | OOD `M=12` (mean +/- std) | Per-Seed OOD | Time/Seed | Q16 Rev (`0.0` / `1.0` SHA) |
|---|---:|---:|---|---:|---|---:|---|
| `ebv4_complex_Ud` | `0.7197 +/- 0.0126` | `0.2520 +/- 0.0175` | `[0.271, 0.230, 0.266, 0.254, 0.238]` | **`0.2062 +/- 0.0090`** | `[0.217, 0.207, 0.199, 0.213, 0.195]` | `106.1s` | **`5/5`** (cancel err `1.53e-4`) |
| `ebv4_complex_Ud_weyl` | `0.4093 +/- 0.0367` | `0.1313 +/- 0.0103` | `[0.123, 0.119, 0.145, 0.133, 0.137]` | `0.1332 +/- 0.0090` | `[0.131, 0.141, 0.125, 0.125, 0.145]` | `116.6s` | **`5/5`** (cancel err `2.29e-4`) |
| `ebv4_real_SL2d` | `0.9543 +/- 0.0087` | `0.2055 +/- 0.0185` | `[0.178, 0.197, 0.211, 0.225, 0.217]` | `0.1477 +/- 0.0226` | `[0.164, 0.164, 0.154, 0.109, 0.146]` | `19.7s` | **`5/5`** (cancel err `1.48e-3`) |
| `real_O2d_cayley` | `0.9716 +/- 0.0059` | `0.1398 +/- 0.0105` | `[0.131, 0.131, 0.156, 0.139, 0.143]` | `0.1352 +/- 0.0093` | `[0.123, 0.137, 0.146, 0.141, 0.129]` | `40.6s` | N/A |
| `nn_gru` | `0.9091 +/- 0.0085` | **`0.2660 +/- 0.0212`** | `[0.246, 0.244, 0.283, 0.291, 0.266]` | `0.2047 +/- 0.0061` | `[0.211, 0.195, 0.203, 0.205, 0.209]` | **`5.6s`** | N/A |

**Pairwise vs `ebv4_complex_Ud` (`KV`):**
- vs `ebv4_complex_Ud_weyl`: Test **`+0.1207`** (`5W/0T/0L`), OOD **`+0.0731`** (`5W/0T/0L`)
- vs `ebv4_real_SL2d`: Test **`+0.0465`** (`5W/0T/0L`), OOD **`+0.0586`** (`5W/0T/0L`)
- vs `real_O2d_cayley`: Test **`+0.1121`** (`5W/0T/0L`), OOD **`+0.0711`** (`5W/0T/0L`)
- vs `nn_gru`: Test `-0.0141` (`1W/0T/4L`), OOD `+0.0016` (`3W/0T/2L`)

**KV Query-Position Breakdown (5-seed means, ruling out recency shortcut):**

| Model | ID `non_last` | ID `last` | ID `early_half` | ID `late_nl` | OOD `non_last` | OOD `last` | OOD `early_half` | OOD `late_nl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ebv4_complex_Ud` | `0.2522` | `0.2500` | `0.2405` | `0.2657` | `0.2047` | `0.2217` | `0.1843` | `0.2294` |
| `ebv4_complex_Ud_weyl` | `0.1257` | `0.1676` | `0.1401` | `0.1092` | `0.1288` | `0.1783` | `0.1263` | `0.1318` |
| `ebv4_real_SL2d` | `0.2104` | `0.1735` | `0.2042` | `0.2174` | `0.1468` | `0.1565` | `0.1522` | `0.1403` |
| `real_O2d_cayley` | `0.1329` | `0.1853` | `0.1333` | `0.1324` | `0.1330` | `0.1565` | `0.1278` | `0.1393` |
| `nn_gru` | **`0.2725`** | `0.2235` | **`0.2625`** | **`0.2841`** | `0.2039` | `0.2130` | `0.1875` | `0.2237` |

Both `nn_gru` (`0.2725`) and `ebv4_complex_Ud` (`0.2522`) learned genuine non-last-position recall (`> 2x` chance `0.1250`), while `ebv4_complex_Ud_weyl` (`0.1257`) and `real_O2d_cayley` (`0.1329`) sat at chance on non-last positions.

---

## 5. Amplitude-Preserving Phase Ablations & Real-Twin Controls

Values below are accuracy **drops** (`unablated - ablated`, positive = worse after ablation; 5-seed mean +/- std). Note: in the raw JSON, real-twin drop keys for `drop_second_half`/`drop_first_half` carry an extra `drop_` prefix (`drop_drop_second_half`, `drop_drop_first_half`) from the auto-delta loop.

### 5.1 `D8_word_problem` Ablation Drops

| Model (base) | `noise_5pct` | `phase_scramble` / `half_polar_ctrl` | `Re_only` / `drop_2nd_half` | `Im_only` / `drop_1st_half` | `conj` / `half_flip_sign` | `swap_re_im` / `swap_halves` | `si_zeroed` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ebv4_complex_Ud` (`0.3117`) | `+0.0018` | `+0.2397` (`s201: +0.9109`) | `+0.1793` (`s201: +0.7520`) | `+0.1223` | `+0.2273` (`s201: +0.8496`) | `+0.2516` | `+0.0090` (`s201: 0.0000`) |
| `ebv4_complex_Ud_weyl` (`0.0773`) | `+0.0001` | `+0.0106` | `+0.0043` | `+0.0074` | `+0.0090` | `+0.0160` | `-0.0019` |
| `ebv4_real_SL2d` (`0.6402`) | `+0.0008` | **`+0.5745`** (`s301-501: +0.924 to +0.935`) | `+0.3160` (`s301: +0.6348`) | `+0.3602` | **`+0.5188`** (`s301-501: +0.834 to +0.873`) | `+0.6031` | N/A |
| `real_O2d_cayley` (`0.0656`) | `-0.0005` | `+0.0005` | `+0.0035` | `+0.0012` | `+0.0055` | `+0.0043` | N/A |
| `nn_gru` (`0.3168`) | `+0.0021` | `+0.2531` (`s101: +0.5389`) | `+0.0949` | `+0.0840` | `+0.2543` (`s101: +0.5430`) | `+0.2613` | N/A |

### 5.2 `KV_associative_recall` Ablation Drops

| Model (base) | `noise_5pct` | `phase_scramble` / `half_polar_ctrl` | `Re_only` / `drop_2nd_half` | `Im_only` / `drop_1st_half` | `conj` / `half_flip_sign` | `swap_re_im` / `swap_halves` | `si_zeroed` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ebv4_complex_Ud` (`0.2520`) | `+0.0006` | `+0.1315 +/- 0.0133` | `+0.0492 +/- 0.0153` | `+0.0387 +/- 0.0157` | `+0.1496 +/- 0.0133` | `+0.1070 +/- 0.0223` | **`-0.0176 +/- 0.0084`** |
| `ebv4_complex_Ud_weyl` (`0.1313`) | `+0.0026` | `+0.0014 +/- 0.0131` | `-0.0008 +/- 0.0149` | `-0.0019 +/- 0.0116` | `+0.0047 +/- 0.0127` | `+0.0078 +/- 0.0139` | `-0.0000 +/- 0.0107` |
| `ebv4_real_SL2d` (`0.2055`) | `-0.0013` | `+0.0793 +/- 0.0122` | `+0.0195 +/- 0.0151` | `+0.0231 +/- 0.0248` | `+0.0777 +/- 0.0106` | `+0.0699 +/- 0.0179` | N/A |
| `real_O2d_cayley` (`0.1398`) | `+0.0013` | `+0.0138 +/- 0.0114` | `+0.0106 +/- 0.0180` | `-0.0031 +/- 0.0093` | `+0.0152 +/- 0.0173` | `+0.0176 +/- 0.0130` | N/A |
| `nn_gru` (`0.2660`) | `-0.0001` | **`+0.1420 +/- 0.0218`** | `+0.0258 +/- 0.0120` | `+0.0387 +/- 0.0144` | `+0.1371 +/- 0.0426` | `+0.1512 +/- 0.0450` | N/A |

**Key takeaway:** Every model that learned the task suffered massive polar-scramble and half-sign-flip drops (`0.54` to `0.94` on `D_8`, `0.08` to `0.15` on `KV`) while ignoring `5%`-norm noise (`<= 0.003`), **whether complex or strictly real**. Thus coordinate-wise polar scrambling does NOT isolate uniquely complex phase computation. Furthermore, `PhaseQueryAttentionReadoutV4`'s imaginary phase-twist (`si_gain`) contributed `0.0000` on `D_8` seed `201` and hurt `KV` by `1.76 pp`.

---

## 6. Full-Rank Hermitian Gram & Phase-Coherence Audit (`N = 256`, Zero Truncation)

All metrics computed on the exact centered `256 x 256` Hermitian Gram matrix `H = Z_c Z_c^H` (real twins evaluated via pseudo-complex pairing `Z = delta[:, :d_half] + i * delta[:, d_half:]`, plus native real Gram `DF`/`NABLA_S` with `||Im(H_real)||_F = 0.0` exactly) vs `50` amplitude-matched per-entry random-phase controls `|Z| * exp(i * phi_rand)`. Minimum possible empirical `p`-value with `50` controls is `1/51 = 0.01961 < 0.02`.

- `DF-EMB-01(H)`: `(sum ev)^2 / sum(ev^2)` on positive eigenvalues of `H`.
- `DF-EMB-01_sq(Im(H))`: `(sum ev^2)^2 / sum(ev^4)` on eigenvalues of `1j * Im(H)` (squared singular values of skew-symmetric `Im(H)`).
- `DF-EMB-01_abs(Im(H))`: `(sum |ev|)^2 / sum(|ev|^2)` on eigenvalues of `1j * Im(H)`.
- `NABLA_S-EMB-01(H)`: `-sum p_k ln(p_k)` (nats) on normalized eigenvalues of `H`.
- `circular_order(Z)`: imported directly from `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/phase.py`.
- `realif_ratio`: `PR([Re(Z_c), Im(Z_c)]) / PR(Re(Z_c))`.

### 6.1 `D8_word_problem` (5-seed means; `ratio = obs / ctrl_mean`; `p<.02` count out of 5 seeds)

| Model (`d_half`) | `im_frac` obs (ratio, `p<.02`) | `DF(H)` obs (ratio, `p<.02`) | `DF_sq(ImH)` obs (ratio, `p<.02`) | `NABLA_S(H)` obs (ratio, `p<.02`) | `circular_order` obs (ratio) | `realif_ratio` obs (ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `ebv4_complex_Ud` (`12`) | `0.5647` (`0.815`, `3/5`) | `7.2339` (`0.683`, **`5/5`**) | `10.7861` (`0.684`, **`5/5`**) | `2.0787` (`0.864`, **`5/5`**) | `0.2453` (`0.953`) | `1.6140` (`0.840`) |
| `ebv4_complex_Ud_weyl` (`12`) | `0.6913` (`1.001`, `0/5`) | `11.5038` (`1.000`, `0/5`) | `20.4943` (`1.003`, `0/5`) | `2.4633` (`1.000`, `0/5`) | `0.2586` (`1.005`) | `1.9276` (`1.005`) |
| `ebv4_real_SL2d` (`6`) | `0.3906` (`0.578`, **`5/5`**) | `2.9634` (`0.588`, **`5/5`**) | `3.8110` (`0.519`, `4/5`) | `1.0523` (`0.622`, **`5/5`**) | `0.3382` (`0.926`) | `1.1713` (`0.625`) |
| `real_O2d_cayley` (`7`) | `0.6970` (`0.999`, `1/5`) | `6.8296` (`0.999`, `0/5`) | `12.7497` (`0.997`, `0/5`) | `1.9334` (`1.000`, `0/5`) | `0.3366` (`1.000`) | `1.9490` (`0.998`) |
| `nn_gru` (`12`) | `0.4786` (`0.693`, **`5/5`**) | `6.4355` (`0.565`, **`5/5`**) | `7.1736` (`0.362`, **`5/5`**) | `2.0939` (`0.852`, **`5/5`**) | `0.2577` (`1.002`) | `1.2895` (`0.673`) |

### 6.2 `KV_associative_recall` (5-seed means; `ratio = obs / ctrl_mean`; `p<.02` count out of 5 seeds)

| Model (`d_half`) | `im_frac` obs (ratio, `p<.02`) | `DF(H)` obs (ratio, `p<.02`) | `DF_sq(ImH)` obs (ratio, `p<.02`) | `NABLA_S(H)` obs (ratio, `p<.02`) | `circular_order` obs (ratio) | `realif_ratio` obs (ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `ebv4_complex_Ud` (`12`) | `0.6740` (`0.977`, **`5/5`**) | `9.7865` (`0.869`, **`5/5`**) | `12.3616` (`0.650`, **`5/5`**) | `2.3803` (`0.971`, **`5/5`**) | `0.2513` (`0.977`) | `1.8216` (`0.952`) |
| `ebv4_complex_Ud_weyl` (`12`) | `0.6857` (`0.994`, `2/5`) | `11.3032` (`0.988`, `2/5`) | `19.3463` (`0.964`, `2/5`) | `2.4543` (`0.997`, `2/5`) | `0.2537` (`0.986`) | `1.8886` (`0.988`) |
| `ebv4_real_SL2d` (`6`) | `0.6333` (`0.944`, `4/5`) | `5.1075` (`0.936`, `4/5`) | `7.4781` (`0.838`, `4/5`) | `1.7054` (`0.978`, `4/5`) | `0.3519` (`0.963`) | `1.6615` (`0.906`) |
| `real_O2d_cayley` (`7`) | `0.6944` (`0.997`, `1/5`) | `6.8265` (`1.001`, `0/5`) | `12.7187` (`1.005`, `0/5`) | `1.9333` (`1.000`, `0/5`) | `0.3405` (`1.011`) | `1.9368` (`0.995`) |
| `nn_gru` (`16`) | `0.4885` (`0.713`, **`5/5`**) | `8.1373` (`0.543`, **`5/5`**) | `7.4710` (`0.297`, **`5/5`**) | `2.3600` (`0.862`, **`5/5`**) | `0.2225` (`1.005`) | `1.2869` (`0.681`) |

**Native real Gram stats (`||Im(H_real)||_F = 0.0` identically):**
- `D_8`: `ebv4_complex_Ud` `DF=11.976, NS=2.629`; `ebv4_complex_Ud_weyl` `DF=22.036, NS=3.133`; `ebv4_real_SL2d` `DF=3.985, NS=1.307`; `real_O2d_cayley` `DF=13.284, NS=2.612`; `nn_gru` `DF=8.710, NS=2.509`.
- `KV`: `ebv4_complex_Ud` `DF=17.933, NS=3.027`; `ebv4_complex_Ud_weyl` `DF=21.336, NS=3.117`; `ebv4_real_SL2d` `DF=8.572, NS=2.297`; `real_O2d_cayley` `DF=13.186, NS=2.609`; `nn_gru` `DF=10.698, NS=2.758`.

**Additional metric checks (exact JSON values):**
- `DF_EMB_01_ImH_abs` mirrors `DF_EMB_01_H` closely (e.g., `D_8` `U(12)` ratio `0.771`, `5/5`; `SL2d` `0.509`, `4/5`; `GRU` `0.615`, `5/5`; `KV` `U(12)` `0.872`, `5/5`; `GRU` `0.556`, `5/5`).
- `complex_gram_ratio_H_over_Re` sits near `1.00` for every model (range `0.922-1.065`, matching null `~1.00`).
- Note on `D_8` seed `201` (`ebv4_complex_Ud`, `1.000` ID test): `im_gram_frac = 0.4484` (ratio `0.644`), `DF(H) = 2.5970` (ratio `0.334`), `DF_sq(ImH) = 4.0852` (ratio `0.527`), `NABLA_S(H) = 1.2595` (ratio `0.563`), `circular_order_Z = 0.1730` (ratio `0.674`), `realif_ratio = 1.4015` (ratio `0.724`). Compare with `D_8` seed `401` (`ebv4_real_SL2d`, `1.000` ID, `0.998` OOD): `im_gram_frac = 0.5120` (ratio `0.730`), `DF(H) = 1.4699` (ratio `0.362`), `DF_sq(ImH) = 2.0000` (ratio `0.352`), `NABLA_S(H) = 0.5161` (ratio `0.337`), `realif_ratio = 1.0024` (ratio `0.510`).

---

## 7. Scientific Limitations & Scope

1. **Small scale, CPU-only, single layer, `c_clean = 0`:** Results test the actual `EigenBuddyV4` single-layer `c_clean = 0` cores at `~3.5k-5.5k` params on CPU in `float32`. They do not rule out gains from `n_layers >= 2`, `c_clean > 0` adaptive branching, `float64` Q16 (which would likely repair `ebv4_real_SL2d`'s `float32` Q16 overflow on `D_8`), or larger CUDA-trained models on continuous/phase-native tasks.
2. **Task-agnostic Weyl modulation choice:** Only fixed-shift `W_{1, beta(x_t)}` was tested to avoid leaking group structure or inflating parameter count. Other Weyl-Heisenberg couplings (for example learned shifts, non-uniform frequency schedules, or phase-resetting at query boundaries) remain untested.
3. **Low absolute KV recall:** At `~5.5k` params and `c_clean = 0`, even `nn_gru` only reached `0.2660` ID / `0.2047` OOD (though reliably `> 2x` chance on non-last positions), so KV primarily differentiates weak generalization and overfitting across architectures.
4. **High seed variance on `D_8`:** Both `ebv4_complex_Ud` (`1/5` at `1.000`) and `ebv4_real_SL2d` (`3/5` at `1.000`) show sharp bimodal convergence on `D_8` within `100` epochs; more seeds or longer schedules could shift exact convergence rates.
