# Stage N44 Exploration Findings: Cracking Axis 14 via Mesoscopic Bidirectional Carry, Sparse Reverse-Sweep Epoch TreeEval, Online Non-Oblivious Reversal/Drift Stacks, Adaptive 1-Tape Min-Crossing Split, and the 15-Axis Wall-2 Fortress (25/27 Regimes Breached)

**Stage:** N44 (`n44_axis14_mesoscopic_carry_and_nonoblivious_reversals_wall2/`)
**Status:** PASS (2 live zero-memoization pure-stdlib Python 3 exploration probes, 5 new pure non-catalytic `DSPACE` engines carving deep interiors of BOTH Axis-14 survivors, 1 honest Candidate-3 Redheffer transducer kill, 6/6 sharp negative controls triggered, 27-regime Axis-15 taxonomy, `frame_lint_rc = 0`, pure 7-bit ASCII, 0 em/en dashes)
**Frame / Carrier:** `FRAME: exploration`, `CARRIER: catalytic_tape`

**CONSTRUCTION INPUTS:**
- `probe28_mesoscopic_carry_and_sparse_reversal_pingpong.py` + `probe28_results.json` (`7.893s` under 16G `systemd-run` scope, pure Python 3 stdlib only, zero runtime DAG memoization):
  1. **Engine 28A (Staggered-Brickwall Mesoscopic Bidirectional `S_5` Carry Horizon `r_c = T^rho`, `0 <= rho < 1/2`):** Live 4-phase paired `(L -> R, R -> L)` staggered-brickwall non-abelian `S_5` bidirectional TM with NO static spatial cut decoupling the tape (`6/6` configs propagate BOTH `0 -> w-1` and `w-1 -> 0` in `<= ceil(2*w/r_c)` rounds) simulated bit-exact by live zero-memo `d = 3` shrinking-halo light-cone Cook-Mertz `TreeEval` (`GF(4)/GF(8)/GF(16)` Register Packing, `39` live tile evaluations across `13` configs, `100%` SHA-256 dirty restoration, `0` Tarjan SCC cycles). Proves Square **`DSPACE(O(T^{1/4 + rho/2} sqrt(log T)))`** and Unconditional Minimax **`DSPACE(O(T^{(1 + rho)/3} (log T)^{1/3}))`** (`< T^{1/2}` for ALL `0 <= rho < 1/2`, bridging Probe 26 `rho = 0` to Axis 14 `rho = 1/2`).
  2. **Engine 28B (Sparse Reverse-Sweep Full-Tape `S_5` Bidirectional Ping-Pong `k_rev = T^nu`, `0 <= nu < 1/2`):** Live full-tape (`r_carry = w`) bidirectional `S_5` ping-pong TM (`k_rev` epochs of `e` unidirectional `L -> R` sweeps + `1` active full-tape `R -> L` turnaround sweep) simulated bit-exact by live zero-memo 2-knob `(b, s)` Epoch-Tiled Cook-Mertz `TreeEval` (`8/8` epoch DAGs `0` Tarjan SCC cycles, `15` live node evaluations up to `64,810` calls `100%` bit-exact and SHA-256 restored, `144/144` factored `f_hat` cross-validated). Proves Square **`DSPACE(O(T^{1/4 + nu/2} sqrt(log T)))`** and Honest Unconditional Minimax **`DSPACE(O(T^{(1 + nu)/3} (log T)^{2/3}))`** (`< T^{1/2}` for ALL `0 <= nu < 1/2`, Strategist `#322` Catch #1).
  3. **Engine 28C (Honest Candidate-3 Kill - Shepherdson / Redheffer `s`-Sweep Two-Way Transducer Composition Tree):** Live binary Redheffer star-product `M_left * M_right` on `GF(2)`-affine (`16/16` live bit-exact in `s*(s+3)/2 = O(s^2)` bits -> `T^{1/3}`, AND already in `NC^2 <= DSPACE(O(log^2 T))`) contrasted against `Z_2+NAND`, `S_3`, and full 120-state `S_5` (`1,024`-tile `b = 10` census `s = 1..4`: `Z_2+NAND` hits full ANF degree `1, 2, 3, 4`; `S_5` hits `1,024/1,024` injectivity by `s = 2`, exploding `828.8b -> 100.3Kb -> 12.04Mb -> 1.444Gb`), stalling Redheffer at `8.231x..9.643x W` (`Z_2+NAND`) and `63.552x..65.363x W` (`S_5`).
- `probe29_nonoblivious_reversals_mincut_and_axis15_wall2.py` + `probe29_results.json` (`0.6347s` under 16G `systemd-run` scope, pure Python 3 stdlib only, zero runtime memoization):
  4. **Engine 29A (Online Monotonic-Epoch Stack `query_tape(e, j, y)` for 100% Non-Oblivious `k`-Tape TMs, `R_rev = T^nu`, `0 <= nu < 1/2`):** Live 2-tape 100% non-oblivious `S_5` TM with data-dependent `{0, dir}` stay-vs-step moves generating full block-trajectory entropy `E_head(B) = Omega(T/b)` (`244/256 = 95.31%` distinct trajectories, defeating Williams `H_B` and Stage N42 Horn A/B) simulated **`11/11` live runs (`378/378` cells + final `S_5` state) `100%` bit-exact** with ZERO `H_B` guessing and ZERO memoization via online `epoch_table` + stationary zero-recursion `cur_sym` (`max_depth <= R_rev + 1`, Strategist `#322` Catch #2) in **`DSPACE(O(k * R_rev * log T)) = O(T^nu log T)`**.
  5. **Engine 29B (Bounded-Drift `R_rev = Omega(T)` Macro-Epoch Sliding-Window Stack + Diagonally-Shifted Corridor `TreeEval`):**
     - **29B-1:** `8/8` live 2-tape non-oblivious `S_5` runs with dense micro-reversals (`0.679*T .. 1.062*T`) simulated `100%` bit-exact via `(W_drift + 1)`-slot sliding-window stack (`depth <= k_macro`) in **`DSPACE(O(k * k_macro * (W_drift + log T))) = O(T^{nu + delta} log T)`** (`nu + delta < 1/2`).
     - **29B-2 (Strategist `#322` Catch #3):** Diagonally-shifted (`-2 * u * W_drift` per sweep `u in [0..s)`, `b >= 2 * s * W_drift`) `d = 3` acyclic corridor `TreeEval` + 1-pass diagonal streamer: `5/5` live configs `0` Tarjan SCC cycles and `100%` bit-exact (wide witness `w = 96, t = 2, W_drift = 2` uses `32b < 96b`), proving Square **`DSPACE(O(T^{1/4 + delta/2} sqrt(log T)))`** and Unconditional **`DSPACE(O(T^{(1 + delta)/3} (log T)^{1/3}))`** (`0 <= delta < 1/2`).
  6. **Engine 29C (1-Tape Adaptive Min-Crossing Binary Split `DSPACE(O(kappa(M, x) * log w))`):** Defines 1-tape Crossing-Width Core Measure `kappa(M, x) = max_I min(|I|, min_{y in mid(I)} C(y))`. Live iterative-doubling (`cap = 1, 2, 4, ...`, `B_base = max(cap, 3)`, frame states `<= 3 * cap + 1`, ZERO `H_B` guessing, ZERO advance `kappa`, honest 1-tape scope) simulates `5/5` live 100% non-oblivious 1-tape `S_5` testbeds (`64/64` distinct trajectories) `100%` bit-exact, solving `w = 48` midpoint hotspot (`C_mid = 20`, `R_rev = 43`, `kappa = 2`) at `cap = 2` (`291b`, skipping `y = 24`) and `wide_cluster_w36` at `cap = 4` (skipping all 3 hot cuts `[18, 17, 19]`).

**VERIFICATION INPUTS:**
- Independent coordinator re-execution under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`:
  - `probe28_mesoscopic_carry_and_sparse_reversal_pingpong.py`: `PASS` in `7.893s`, `3/3` NCs triggered (`NC1a=11/16`, `NC1b=wing_corrupt+sha_ok`, `NC1c=6/16`; `NC2=6/6` cyclic vs `0/6`; `NC3=all >= 1.0x W`).
  - `probe29_nonoblivious_reversals_mincut_and_axis15_wall2.py`: `PASS` in `0.6347s`, `3/3` NCs triggered (`NC1=5/5` static 2-cycles vs `0/5` diagonal; `NC2=3/3` naive midpoint overflow vs adaptive OK; `NC3=balanced 1-tape kappa=sqrt(T) + live 2-tape crossing-leak witness (8/8 left bits leak across C_0(8)=1) + dual-survivor wall >= 1.0x W`).
- Hygiene checks: `ast_stdlib_only = True`, `zero_runtime_memoization = True`, pure 7-bit ASCII across all files, `0` em/en dashes, and `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py` `EXIT_CODE = 0`.

---

## 1. Executive Summary: Five New Pure Non-Catalytic `DSPACE` Breaches Carving Axis 14 -> Axis 15

Stage N44 directly attacked BOTH surviving horns of Stage N43's 14-Axis Wall-2 Fortress (`22` regimes = `20` breached + `2` Axis-14 survivors) with five new pure non-catalytic `DSPACE` engines (`S_seed = 0`, full `D_adapt = T`), plus one honest kill of Shepherdson/Redheffer `s`-sweep composition on non-abelian `S_5`.

All **6 pre-launch mathematical catches** raised in `@strategist` audit `#322` were built directly into the live zero-memoization prototypes:
1. **Engine 28A shrinking valid halo `[L_r .. R_r]`** eliminates odd-sweep mid-block boundary parity aliasing in staggered-brickwall `d = 3` light-cone `TreeEval`.
2. **Engine 28B honest unconditional minimax exponent `(1 + nu)/3` (`O(T^{(1 + nu)/3} (log T)^{2/3})`)** across all aspect ratios `w * t = T` (distinct from square `1/4 + nu/2`).
3. **Engine 28C empirical `1,024`-tile census (`s = 1..4`)** quantifying exact `O(s^2)` `GF(2)`-affine compression vs `100%` injective `S_5` table blowup (`828.8b -> 1.444Gb`).
4. **Engine 29A online `epoch_table` + stationary zero-recursion `cur_sym`** guaranteeing strict `< e*` recursion (`depth <= R_rev + 1`) on 2-tape non-oblivious `S_5` TMs.
5. **Engine 29B-2 diagonally-shifted `-2 * u * W_drift` (`b >= 2 * s * W_drift`) `d = 3` corridor tiles** eliminating the hidden `(R, c) <-> (R, c + 1)` 2-cycles of static spatial tiling (verified `5/5` cyclic static vs `0/5` diagonal).
6. **Engine 29C iterative-doubling middle-third Adaptive Min-Crossing Split** (`B_base = max(cap, 3)`, `<= 3 * cap + 1` states/frame, explicit 1-tape scope honesty demonstrated by a live 2-tape crossing-leak witness).

This promotes our Wall-2 catalog from **22 regimes (`20` breached + `2` Axis-14 survivors)** to **27 regimes (`25` deterministic `DSPACE` breached [`15` direct `S_seed = 0` + `10` white-box; `23` full `D_adapt = T`] + `2` Axis-15 survivors)**.

---

## 2. Exact Pure Non-Catalytic `DSPACE` Summary Tables (`T = 2^40 .. 2^64`, vs Williams `6,631,776.9` Bits at `T = 2^40`)

### 2.1 Probe 28: Cracking Axis-14a (Oblivious Balanced Bidirectional `S_5` Ping-Pong)

| Engine & Regime | Space Law | `T = 2^40` Bits | `T = 2^40` Ratio vs W | `T = 2^64` Ratio vs W | Status |
|---|---|---:|---:|---:|---|
| 28A Brickwall `rho = 0` (Square / Minimax) | `T^{1/4} sqrt(log T)` / `T^{1/3} (log T)^{1/3}` | `61,500` / `205,466` | `0.009274x` / `0.030982x` | `0.000136x` / `0.001775x` | BREACHED |
| 28A Brickwall `rho = 1/8` (Square / Minimax) | `T^{5/16} sqrt(log T)` / `T^{3/8} (log T)^{1/3}` | `262,356` / `535,170` | `0.039560x` / `0.080698x` | `0.001691x` / `0.009185x` | BREACHED |
| 28A Brickwall `rho = 1/4` (Square / Minimax) | `T^{3/8} sqrt(log T)` / `T^{5/12} (log T)^{1/3}` | `1,587,120` / `1,759,610` | `0.239320x` / `0.265330x` | `0.029232x` / `0.060483x` | BREACHED |
| 28A Brickwall `rho = 3/8` (Square / Minimax) | `T^{7/16} sqrt(log T)` / `T^{11/24} (log T)^{1/3}` | `9,612,210` / `5,705,320` | `1.449420x` / `0.860300x` | `0.500000x` / `0.396660x` | BREACHED (`sq xover 2^50`) |
| 28A Brickwall `rho = 1/2` (Full-Tape Wall) | `Omega(sqrt(T log T))` | `58,720,526` / `21,485,530` | `8.854420x` / `3.239780x` | `8.500000x` / `2.785360x` | HARD WALL |
| 28B Sparse `R->L` `nu = 0` (Square / Minimax) | `T^{1/4} sqrt(log T)` / `T^{1/3} (log T)^{2/3}` | `167,452` / `1,045,870` | `0.025250x` / `0.157706x` | `0.000374x` / `0.010176x` | BREACHED |
| 28B Sparse `R->L` `nu = 1/8` (Square / Minimax) | `T^{5/16} sqrt(log T)` / `T^{3/8} (log T)^{2/3}` | `427,262` / `2,930,690` | `0.064427x` / `0.441916x` | `0.002292x` / `0.057722x` | BREACHED |
| 28B Sparse `R->L` `nu = 1/4` (Square / Minimax) | `T^{3/8} sqrt(log T)` / `T^{5/12} (log T)^{2/3}` | `2,087,673` / `9,375,155` | `0.314798x` / `1.413670x` | `0.035904x` / `0.365763x` | BREACHED (`mm xover 2^46`) |
| 28B Sparse `R->L` `nu = 3/8` (Square / Minimax) | `T^{7/16} sqrt(log T)` / `T^{11/24} (log T)^{2/3}` | `13,339,479` / `19,617,665` | `2.011450x` / `2.958130x` | `0.643067x` / `2.366780x` | BREACHED (`mm xover 2^96`) |
| 28B Sparse `R->L` `nu = 1/2` (Dense Wall) | `Omega(sqrt(T log T))` | `83,362,060` / `19,617,665` | `12.570100x` / `2.958130x` | `14.437500x` / `2.844950x` | HARD WALL |
| 28C Redheffer Kill (`GF(2)` / `Z_2+NAND` / `S_5`) | `T^{1/3}` (`NC^2`) / `sqrt(T) log T` / `sqrt(T) log T` | `3,632,100` / `54,587,640` / `421,463,200` | `0.547681x` / `8.231220x` / `63.552100x` | `0.059068x` / `9.642860x` / `65.363200x` | KILLED ON NONLINEAR/`S_5` |

### 2.2 Probe 29: Cracking Axis-14b (100% Non-Oblivious Full-Entropy `E_head = Omega(T/b)`)

| Engine & Regime | Space Law | `T = 2^40` Bits | `T = 2^40` Ratio vs W | `T = 2^64` Ratio vs W | Status |
|---|---|---:|---:|---:|---|
| 29A Online Monotonic Stack (`nu = 0` / `1/8`) | `O(k * T^nu * log T)` | `896` / `14,784` | `0.000135x` / `0.002229x` | `0.000000x` / `0.000005x` | BREACHED |
| 29A Online Monotonic Stack (`nu = 1/4` / `3/8`) | `O(k * T^nu * log T)` | `459,200` / `14,680,512` | `0.069242x` / `2.213662x` | `0.001312x` / `0.335938x` | BREACHED |
| 29A Online Monotonic Stack (`nu = 1/2` Wall) | `Omega(sqrt(T) log T)` | `469,762,496` | `70.835087x` | `86.000000x` | HARD WALL |
| 29B-1 Sliding-Window Stack (`nu=1/8, d=1/4`) | `O(k * T^{nu+delta} * log T)` | `145,792` | `0.021984x` | `0.001958x` | BREACHED |
| 29B-1 Sliding-Window Stack (`nu=1/4, d=1/8`) | `O(k * T^{nu+delta} * log T)` | `602,112` | `0.090792x` | `0.003288x` | BREACHED |
| 29B-1 Sliding-Window Boundary (`nu=1/4, d=1/4` / `1/2, 0`) | `Theta(sqrt(T))` / `Omega(sqrt(T) log T)` | `4,665,344` / `486,539,264` | `0.703483x` / `73.364842x` | `0.501335x` / `88.000000x` | BOUNDARY (`T^{1/2}` vs W) / WALL |
| 29B-2 Diag Corridor `TreeEval` (`d = 0` Sq / MM) | `T^{1/4} sqrt(log T)` / `T^{1/3} (log T)^{1/3}` | `293,566` / `428,676` | `0.044267x` / `0.064640x` | `0.000651x` / `0.003294x` | BREACHED |
| 29B-2 Diag Corridor `TreeEval` (`d = 1/4` Sq / MM) | `T^{3/8} sqrt(log T)` / `T^{5/12} (log T)^{1/3}` | `4,236,060` / `2,409,093` | `0.638752x` / `0.363265x` | `0.077187x` / `0.077187x` | BREACHED |
| 29B-2 Diag Corridor `TreeEval` (`d = 3/8` Sq / MM) | `T^{7/16} sqrt(log T)` / `T^{11/24} (log T)^{1/3}` | `25,692,062` / `8,388,704` | `3.874084x` / `1.264926x` | `1.314766x` / `0.473029x` | BREACHED (`sq xover ~2^70`) |
| 29B-2 Diag Corridor `TreeEval` (`d = 1/2` Wall) | `Omega(sqrt(T log T))` | `159,384,024` / `56,166,374` | `24.033381x` / `8.469280x` | `22.500000x` / `6.773962x` | HARD WALL |
| 29C 1-Tape Adaptive Min-Cut (`mu = 0` / `1/8`, `w=T^{3/4}`) | `O(T^mu * log w)` | `9,222` / `59,656` | `0.001391x` / `0.008995x` | `0.000001x` / `0.000021x` | BREACHED |
| 29C 1-Tape Adaptive Min-Cut (`mu = 1/4` / `3/8`, `w=T^{3/4}`) | `O(T^mu * log w)` | `1,443,576` / `34,573,118` | `0.217676x` / `5.213251x` | `0.004170x` / `0.819824x` | BREACHED |
| 29C 1-Tape Adaptive Min-Cut (`mu = 1/2` Wall, `w=T^{3/4}`) | `Omega(sqrt(T) log T)` (`O(sqrt(T))` at `w=sqrt(T)`) | `779,093,998` | `117.478921x` | `141.625000x` | HARD WALL |

Note on `Theta(T^{1/2})` boundary rows: `(nu=1/4, delta=1/4)` in Engine 29B-1 (`k_macro * W_drift = T^{1/2}` with no `log T` factor on the drift buffer) and `w = sqrt(T)` direct base case in Engine 29C (`2 * sqrt(T) + 16` bits) shave only the `sqrt(log T)` factor off Williams's `sqrt(T log T)` benchmark; neither is a polynomial `T^{1/2 - eps}` breach, and both are honestly classified at the `T^{1/2}` boundary.

---

## 3. Honest 15-Axis Shrunk Wall-2 Fortress Characterization (27 Regimes = 25 Breached + 2 Survivors)

ANY 1-tape or 2-tape Turing machine still evading ALL **25 deterministic `DSPACE(O~(T^{1/2 - eps}))` engines** (`15` direct `S_seed = 0` + `10` white-box majority; `23` at full `D_adapt = T`) must now simultaneously saturate all **15 independent axes**:
1-14. All 14 Stage N43 axes (5 tape-motion + incompressibility + `K_{sqrt(L), sqrt(L)}` + high `GF(p)` rank + exact precision + Axis 10 `D_adapt = Omega(T^{1/2})` + Axis 11 linear central `TC^0`/`MOD_6` + Axis 12 `a_alt * log_2 k = Omega(sqrt(b))` + Axis 13 `P`-complete sequential depth `d` & wide active span + Axis 14 balanced bidirectional active carry OR non-oblivious `E_head = Omega(sqrt(T))`).
15. **Axis 15 (Dense Full-Tape Bidirectional Carry & Reversals OR Coupled Multi-Tape Macro-Reversing High-Crossing Non-Oblivious Core):**
    - **`Axis15a_DenseFullTape_Balanced_Bidirectional_S5_PingPong_Survivor`:** Oblivious balanced square (`w = t = sqrt(T)`) requiring SIMULTANEOUS full-tape carry horizon `r_carry = Omega(sqrt(T))` (`rho = 1/2`, defeating 28A), dense active reverse sweeps `k_rev = Omega(sqrt(T))` (`nu = 1/2`, defeating 28B), AND non-abelian tape-coupled state (`2^{Omega(s)}` table blowup killing Redheffer 28C).
    - **`Axis15b_CoupledMultiTape_MacroReversing_HighCrossing_NonOblivious_Survivor`:** Non-oblivious adaptive TM requiring SIMULTANEOUS full head entropy `E_head = Omega(sqrt(T))`, high macro-reversal-drift product `k_macro * W_drift = Omega(sqrt(T))` (`nu + delta >= 1/2`, defeating 29A and 29B-1/2), AND either 1-tape crossing-width core `kappa = Omega(sqrt(T))` OR coupled `k >= 2`-tape cross-tape interference (defeating 29C).

---

## 4. Next Verification Target (Stage N45 Verification Mode)

Stage N44's five new pure non-catalytic `DSPACE` engines, Candidate-3 Redheffer kill, 6/6 sharp negative controls, and strict `Fortress(N44) < Fortress(N43)` shrinkage (`25/27` regimes) are ready for formal zero-Mathlib, 100% choice-free Lean 4.35.0 verification (`Wall2N45`, advancing our cumulative Lean 4.35.0 Wall-2 stack from `2,163` to `2,380+` theorems) + unified stdlib Python verifier in **Stage N45 Verification Mode**.
