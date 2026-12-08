# Q57 Adversarial Refutation Report #1 (Graph, Max-Flow, Non-Dyadic L, Cyclic Shift, Expander & Scaling Lens)

- **Question:** Q57 (`q57_mera_holography`, Living Formula v2.3, prediction `P-004`)
- **Date:** 2026-12-08
- **Role:** Adversarial Refuter #1 (Exact Max-Flow/Min-Cut, Non-Dyadic L, Cyclic Shift, Expander & Scaling Attack Lens)
- **Independent Script:** `THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_graph.py` (clean-room; zero imports from `run_q57_mera_holography.py`)
- **Verdict:** **UNREFUTED**

---

## Executive Summary

Every preregistered `P-004` falsifier condition for **C1** and **C2** survives clean-room dual-solver reproduction (6,520 queries with zero mismatches between pure-Python Edmonds-Karp, `scipy.sparse.csgraph.maximum_flow`, and `results/q57_metrics.json`), exhaustive non-dyadic/odd/prime subregion sweeps (`L in {1..32}` x all 64 cyclic shifts), cross-scale `N = 256` verification, 100-seed and 1,000-seed fresh wire-shuffle stress tests, and sparser random 3-regular expander controls (`|E| = 96 < 112`).

Accordingly, the formal verdict is **UNREFUTED**. However, the adversarial campaign uncovered **six concrete scope boundaries and methodological caveats** that must be respected to avoid overclaiming:

1. **Contiguity scope boundary (`k = 1` only):** Splitting `L = 32` into `k` disjoint intervals scales exact min-cut linearly with the number of boundary endpoints `2*k` (`k = 2` immediately hits `8 > 4` on Primary A1 `R = 2` and `20 > 12` on Diagnostic A2 `R = 6`; `k = 32` alternating sites hits `32` on A1 and `64` on A2).
2. **1D locality vs. MERA hierarchy specificity:** Fixed-depth `R_small = 2` constant min-cut (`<= 4`, exact `slope = 0.000000`) AND wire-shuffle blowup (`16.02x >= 3.0x`) are **not uniquely MERA-specific** -- a flat 1D nearest-neighbor brick-wall Feistel circuit with **zero tree hierarchy** reproduces both cleanly. What is genuinely MERA/hierarchical-tree-specific is achieving **full-system causal mixing in logarithmic depth `R_full = log2(N)` (`diameter = 12`) without triggering extensive volume-law `O(L)` min-cut** (whereas 1D brick-wall requires `R_mix = N/2 = 32` rounds for antipodal causal reach, where its spacetime min-cut explodes to exact volume law `min_cut(L) = L`, `cut(32)/32 = 1.0000`).
3. **Pure binary tree (TTN) vs. disentangler MERA at `R_full = 6`:** Because `M_top = 64 >> 6 = 1`, the pinned Primary A1 graph at `R_full = 6` has zero top-ring edges and zero horizontal disentanglers -- it is a pure complete binary tree (`|V| = 127, |E| = 126`, max cut `6`, `6/32 = 0.1875 <= 0.25`). The full-layer horizontal-disentangler MERA (Diagnostic A2, `|E| = 189`) reaches the full `2 * R_full = 12` bound at `L = 32` and therefore **exceeds `0.25` at `N = 64`** (`12/32 = 0.3750`, shift-mean `10.0625/32 = 0.3145`), dropping below `0.25` only for `N >= 128` (`0.2188` at `N = 128`, `0.1250` at `N = 256`). C1 survives because the brief explicitly pinned Primary A1 for the `N = 64` gate.
4. **Finite-size under-saturation and fixed-offset aliasing on C1:**
   - At `N = 64, R_small = 2`, Primary A1 `max_shift` and `mean_shift` slopes on `{4, 8, 12, 16, 24, 32}` are `+0.022059 > 0.01` (and 48/64 fixed offsets exceed `0.01`, peaking at `+0.044118` for `offset % 4 == 2`), while `run_q57_mera_holography.py` gated only `offset = 0` (`0.000000`). This is **not** linear growth in `L`: it comes 100% from finite-size under-saturation below the cap `4` at `L = 4 = 2^{R_small}` (`max_shift(4) = 3 < 4`), whereas **every `L in {6..32}`** is identically flat (`max_shift = 4`, `mean_shift = 3.5`, exact slope `0.000000`), and the `{4..N/2}` OLS slope decays as `O(1/N)` (`0.022059` at `N=64` -> `0.008718` at `N=128` -> `0.003323` at `N=256`).
   - At `N = 64, R_full = 6`, `offset = 0` alone is a lattice-aliased signed-binary (NAF) oscillation `[1, 1, 1, 2, 1, 2, 1]` (`R2_log = 0.1380 > R2_lin = 0.0629`), and 10/64 individual fixed offsets fail `R2_log > R2_lin` on the 7-point dyadic grid (2/64 on all `L in {1..32}`). Removing dyadic aliasing via cyclic shift averaging yields near-exact logarithmic scaling `R2_log = 0.9988..0.9997` across all grids and `N in {64, 128, 256}`, matching the exact asymptotic binary-tree NAF law `~ (2/3) * log2(L)`.
5. **Concavity trap in `R2_log > R2_lin`:** Due to periodic cut symmetry `min_cut(L) = min_cut(N - L)`, even volume-law random 3-regular expanders (`cut(32)/32 = 1.5312`) produce `R2_log = 0.9731 > R2_lin = 0.9125` over `L <= N/2` (restricting to `L <= N/4 = 16` restores `R2_lin = 0.9923 > R2_log = 0.9630`). Hence C1's `min_cut(32)/32 <= 0.25` and `<= 2 * R_full` constraints are strictly load-bearing alongside `R2_log > R2_lin`.
6. **Single-seed tail at `R_full = 6` and Topology B disconnectedness:** Across 100 (and 1,000) fresh wire-shuffle seeds on Primary A1 `R_full = 6`, the ensemble mean (`21.84`, ratio `3.64x` vs `max_shift = 6`, `5.18x` vs `mean_shift`, `21.84x` vs `off0`) and `100%` of individual seeds against `off0` and `mean_shift` pass `>= 3.0x`, but `3/100` (`23/1000` = `2.3%`) single seeds dip to `cut in {14..17}` (`2.33x..2.83x`) against adversarial worst-case `max_shift = 6` (`0/1000` at `R_small = 2`). Topology B (`|E| = 64 < 112`) consists of 32 disconnected `K_2` pairs, giving exact `2 * L` on all 2,048 contiguous subregions but `min_cut = 0` on non-contiguous antipodal-paired subsets `{0..15} U {32..47}`.

---

## Reproducible Command and Exit Code

```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_graph.py
```

- **Exit code:** `0`
- **ASCII check:** `ASCII_OK 49858` (verified 0 bytes >= 128)

---

## Attack 1: Clean-Room Dual-Solver Max-Flow Cross-Check

Re-implemented all graph constructors directly from the brief specification with zero imports from `run_q57_mera_holography.py`, and solved every query in `results/q57_metrics.json` with **two** independent exact integer solvers: (1) pure-Python Edmonds-Karp with explicit residual-partition cut-edge verification (`max_flow == cut_edges`), and (2) `scipy.sparse.csgraph.maximum_flow`.

### Verbatim Output Excerpt (Attack 1)

```text
========================================================================
ATTACK 1: CLEAN-ROOM MAX-FLOW CROSS-CHECK (Edmonds-Karp + SciPy)
========================================================================
  A1_N64_R2_c1    : |V|=112, |E|=112, queries= 384, EK_vs_SciPy_diff=0, json_mismatches=0
  A1_N64_R2_all7  : |V|=112, |E|=112, queries= 448, EK_vs_SciPy_diff=0, json_mismatches=0
  A1_N64_R6       : |V|=127, |E|=126, queries= 448, EK_vs_SciPy_diff=0, json_mismatches=0
  A1_N128_R2      : |V|=224, |E|=224, queries= 768, EK_vs_SciPy_diff=0, json_mismatches=0
  A1_N128_R7      : |V|=255, |E|=254, queries= 768, EK_vs_SciPy_diff=0, json_mismatches=0
  A2_N64_R2_c1    : |V|=112, |E|=144, queries= 384, EK_vs_SciPy_diff=0, json_mismatches=0
  A2_N64_R6       : |V|=127, |E|=189, queries= 448, EK_vs_SciPy_diff=0, json_mismatches=0
  A2_N128_R2      : |V|=224, |E|=288, queries= 768, EK_vs_SciPy_diff=0, json_mismatches=0
  A2_N128_R7      : |V|=255, |E|=381, queries= 768, EK_vs_SciPy_diff=0, json_mismatches=0
  B_N64_R2        : |V|= 64, |E|= 64, queries= 448, EK_vs_SciPy_diff=0, json_mismatches=0
  B_N128_R2       : |V|=128, |E|=128, queries= 768, EK_vs_SciPy_diff=0, json_mismatches=0
  wire_shuffled_primary_n64_r2  : 20-seed cuts exact_match=True, mean=21.8500 (ref=21.8500)
  wire_shuffled_primary_n64_r6  : 20-seed cuts exact_match=True, mean=21.6500 (ref=21.6500)
  wire_shuffled_diag_n64_r2     : 20-seed cuts exact_match=True, mean=40.2000 (ref=40.2000)
  wire_shuffled_diag_n64_r6     : 20-seed cuts exact_match=True, mean=46.0000 (ref=46.0000)
  wire_shuffled_primary_n128_r2 : 20-seed cuts exact_match=True, mean=43.9500 (ref=43.9500)
  wire_shuffled_primary_n128_r7 : 20-seed cuts exact_match=True, mean=43.6500 (ref=43.6500)
ATTACK 1 SUMMARY: total_dual_solver_queries=6520, EK_vs_SciPy_disagreements=0, json_mismatches=0, max_float_err=4.97e-11
```

**Why Attack 1 failed to refute:** Every reported integer min-cut, shift statistic, OLS fit, and 20-seed shuffle trajectory across all 6,520 Dinic calls in `results/q57_metrics.json` is independently reproduced to exact integer equality (`max_float_err = 4.97e-11` from JSON 10-decimal rounding).

---

## Attack 2 (Attack C1): Non-Dyadic & Prime L, All 64 Shifts, Fixed Offsets, N = 256, Diagnostic A2, and Disconnected Subregions

### 2A. Primary MERA A1 (`R_small = 2`, `N = 64, 128, 256`)

Exhaustive evaluation of ALL `32 x 64 = 2,048` contiguous subregions `L in {1..32}` across all 64 cyclic shifts:

```text
--- 2A. Primary MERA A1 (N=64, R_small=2): Exhaustive L=1..32 x 64 shifts ---
   L  off0  min   mean    max  |   L  off0  min   mean    max
   1     1    1   1.000    1  |  17     3    3   3.500    4
   2     1    1   1.500    2  |  18     3    3   3.500    4
   3     2    2   2.000    2  |  19     3    3   3.500    4
   4     2    2   2.500    3  |  20     2    2   3.500    4
   5     3    3   3.000    3  |  21     3    3   3.500    4
   6     3    3   3.500    4  |  22     3    3   3.500    4
   7     3    3   3.500    4  |  23     3    3   3.500    4
   8     2    2   3.500    4  |  24     2    2   3.500    4
   9     3    3   3.500    4  |  25     3    3   3.500    4
  10     3    3   3.500    4  |  26     3    3   3.500    4
  11     3    3   3.500    4  |  27     3    3   3.500    4
  12     2    2   3.500    4  |  28     2    2   3.500    4
  13     3    3   3.500    4  |  29     3    3   3.500    4
  14     3    3   3.500    4  |  30     3    3   3.500    4
  15     3    3   3.500    4  |  31     3    3   3.500    4
  16     2    2   3.500    4  |  32     2    2   3.500    4
Global max over ALL 32x64=2048 contiguous subregions (N=64, R=2): 4 (bound=4)
  Slopes[prereg {4,8,12,16,24,32}]: off0=+0.000000, mean_shift=+0.022059, max_shift=+0.022059
  Slopes[all L in {4..32}        ]: off0=+0.000000, mean_shift=+0.010099, max_shift=+0.013300
  Slopes[all L in {1..32}        ]: off0=+0.022544, mean_shift=+0.038948, max_shift=+0.046371
  Slopes[odd L in {5..31}        ]: off0=+0.000000, mean_shift=+0.007143, max_shift=+0.014286
  Slopes[prime L in {5..31}      ]: off0=+0.000000, mean_shift=+0.009046, max_shift=+0.018092
  Slopes[L in {6..32}            ]: off0=-0.004274, mean_shift=+0.000000, max_shift=+0.000000
  Slopes[L in {8..32}            ]: off0=+0.000000, mean_shift=+0.000000, max_shift=+0.000000
  Fixed-offset slopes on {4,8,12,16,24,32} (mod 4 pattern): off%4==0: 0.000000, off%4==1: 0.022059, off%4==2: 0.044118, off%4==3: 0.022059 -> 48/64 offsets exceed 0.01!
  Fixed-offset slopes on ALL L in {4..32} (mod 4 pattern): off%4==0: 0.000000, off%4==1: 0.009852, off%4==2: 0.020197, off%4==3: 0.010345 -> 32/64 offsets exceed 0.01!
  Cross-scale N=64, 128, 256 finite-size saturation check (Primary A1, R_small=2):
    N= 64 grid=[4, 8, 12, 16, 24, 32]: max_vals=[3, 4, 4, 4, 4, 4], off0_slope=0.000000, max_slope=0.022059, mean_slope=0.022059, off2_slope=0.044118, max_slope(L>=8)=0.000000
    N=128 grid=[4, 8, 16, 32, 48, 64]: max_vals=[3, 4, 4, 4, 4, 4], off0_slope=0.000000, max_slope=0.008718, mean_slope=0.008718, off2_slope=0.017436, max_slope(L>=8)=0.000000
    N=256 grid=[4, 8, 16, 32, 64, 96, 128]: max_vals=[3, 4, 4, 4, 4, 4, 4], off0_slope=0.000000, max_slope=0.003323, mean_slope=0.003323, off2_slope=0.006647, max_slope(L>=8)=0.000000
```

**Analysis of `max_shift` slope = `0.022059` at `N = 64`:**
- Primary A1 at `R_small = 2` partitions the ring into `N/4` depth-2 binary blocks of size `2^{R_small} = 4` joined by a top-scale ring.
- For any `L >= 6` (up to `N - 6`), each endpoint independently contributes `1` if aligned to `0 mod 4` and `2` otherwise, yielding exact closed-form `max_shift = 4` and `mean_shift = 3.5` identically across EVERY `L in {6..32}` (exact slope `0.000000`), including every odd and prime `L >= 7`.
- At `L = 4`, a 4-site contiguous block cannot straddle two disjoint depth-2 blocks with 4 cut edges (`offset % 4 == 2` splits cleanly into two complete pairs costing `1 + 1 = 2`; `offset % 4 in {1, 3}` costs `2 + 1 = 3`). Thus `[3, 4, 4, 4, 4, 4]` is **finite-size under-saturation below the cap `4` at `L = 4`**, NOT linear growth in `L`. As `N` scales (`64 -> 128 -> 256`), the OLS slope of `[3, 4, ..., 4]` decays monotonically as `O(1/N)` (`0.022059 -> 0.008718 -> 0.003323`, passing `<= 0.01` at both `N = 128` and `N = 256`; even worst-case `offset % 4 == 2` drops to `0.006647 <= 0.01` at `N = 256`).
- Meanwhile, `offset = 0` gives exact slope `0.000000` on `{4, 8, 12, 16, 24, 32}`, on all `L in {4..32}`, and on odd/prime `L >= 5`; and Diagnostic A2 gives exact constant `4` (`slope = 0.000000`) across all `L in {4..32}` and all 64 shifts. This does NOT constitute a mathematical violation of C1, though `run_q57_mera_holography.py` should be noted as having gated `slope <= 0.01` on `offset = 0` (`0.0`) rather than `max_shift` (`0.022059` at `N = 64`).

### 2B. Primary MERA A1 (`R_full = log2(N)`, `N = 64` and `N = 256`) & Diagnostic A2 (`R_full = 6..8`)

```text
--- 2B. Primary MERA A1 (N=64, R_full=6): Exhaustive L=1..32 x 64 shifts ---
   L  off0  min   mean    max  |   L  off0  min   mean    max
   1     1    1   1.000    1  |  17     2    2   3.625    5
   2     1    1   1.500    2  |  18     2    2   3.688    5
   3     2    2   2.000    2  |  19     3    3   3.750    5
   4     1    1   2.250    3  |  20     2    2   3.812    5
   5     2    2   2.500    3  |  21     3    3   3.875    5
   6     2    2   2.625    4  |  22     3    3   3.906    6
   7     2    2   2.750    3  |  23     3    3   3.938    5
   8     1    1   2.875    4  |  24     2    2   3.969    6
   9     2    2   3.000    4  |  25     3    3   4.000    5
  10     2    2   3.125    4  |  26     3    3   4.031    6
  11     3    3   3.250    4  |  27     3    3   4.062    5
  12     2    2   3.312    4  |  28     2    2   4.094    5
  13     3    3   3.375    4  |  29     3    3   4.125    5
  14     2    2   3.438    5  |  30     2    2   4.156    6
  15     2    2   3.500    4  |  31     2    2   4.188    5
  16     1    1   3.562    5  |  32     1    1   4.219    6
Global max over ALL 32x64=2048 contiguous subregions (N=64, R=6): 6 (bound=12), attained at L=[22, 24, 26, 30, 32]
  Log vs Lin OLS [prereg {2,4,8,12,16,24,32}]:
    offset_0  : R2_log=0.138047 (slope=0.1272) vs R2_lin=0.062921 (slope=0.0112) -> log>lin=True
    mean_shift: R2_log=0.999240 (slope=0.6777) vs R2_lin=0.854875 (slope=0.0820) -> log>lin=True
    max_shift : R2_log=0.962827 (slope=1.0302) vs R2_lin=0.885250 (slope=0.1292) -> log>lin=True
  Log vs Lin OLS [all L in {1..32}]:
    offset_0  : R2_log=0.268795 (slope=0.2969) vs R2_lin=0.179004 (slope=0.0319) -> log>lin=True
    mean_shift: R2_log=0.998775 (slope=0.6598) vs R2_lin=0.844717 (slope=0.0799) -> log>lin=True
    max_shift : R2_log=0.888833 (slope=0.9473) vs R2_lin=0.750182 (slope=0.1146) -> log>lin=True
  Log vs Lin OLS [all L in {2..32}]:
    offset_0  : R2_log=0.201605 (slope=0.2931) vs R2_lin=0.135256 (slope=0.0278) -> log>lin=True
    mean_shift: R2_log=0.998739 (slope=0.6674) vs R2_lin=0.880787 (slope=0.0726) -> log>lin=True
    max_shift : R2_log=0.851826 (slope=0.9561) vs R2_lin=0.750948 (slope=0.1040) -> log>lin=True
  Log vs Lin OLS [odd L in {1,3,...,31}]:
    offset_0  : R2_log=0.547003 (slope=0.3432) vs R2_lin=0.374613 (slope=0.0404) -> log>lin=True
    mean_shift: R2_log=0.999273 (slope=0.6497) vs R2_lin=0.832389 (slope=0.0844) -> log>lin=True
    max_shift : R2_log=0.955084 (slope=0.8915) vs R2_lin=0.770155 (slope=0.1140) -> log>lin=True
  Log vs Lin OLS [prime L in {3,5,...,31}]:
    offset_0  : R2_log=0.225224 (slope=0.2237) vs R2_lin=0.119403 (slope=0.0187) -> log>lin=True
    mean_shift: R2_log=0.999118 (slope=0.6528) vs R2_lin=0.902740 (slope=0.0711) -> log>lin=True
    max_shift : R2_log=0.936781 (slope=0.9527) vs R2_lin=0.776547 (slope=0.0993) -> log>lin=True
  Individual fixed-offset audit [A1 R=6 prereg {2,4,8,12,16,24,32}]: 54/64 pass R2_log>R2_lin; 10/64 FAIL (mean R2_log=0.8307, mean R2_lin=0.7164)
    Sample failing offsets (first 10): [8, 12, 16, 20, 24, 40, 44, 48, 52, 56]
  Individual fixed-offset audit [A1 R=6 ALL L in {1..32}]: 62/64 pass R2_log>R2_lin; 2/64 FAIL (mean R2_log=0.6562, mean R2_lin=0.5589)
    Sample failing offsets (first 10): [16, 48]
  Cross-scale N=256, R_full=8 (Primary A1, all 256 shifts):
    |V|=511, |E|=510, bound=2*8=16
    max_shift=[2, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8], ratio128_max=0.062500
    mean_shift=[1.5, 2.25, 2.875, 3.312, 3.562, 3.969, 4.219, 4.641, 4.891, 5.305, 5.555], ratio128_mean=0.043396
    offset_0=[1, 1, 1, 2, 1, 2, 1, 2, 1, 2, 1]
    Fit[offset_0  ]: R2_log=0.083241 (slope=0.0767) vs R2_lin=0.011397 (slope=0.0013) -> log>lin=True
    Fit[mean_shift]: R2_log=0.999656 (slope=0.6724) vs R2_lin=0.759196 (slope=0.0270) -> log>lin=True
    Fit[max_shift ]: R2_log=0.974002 (slope=1.0213) vs R2_lin=0.775826 (slope=0.0420) -> log>lin=True
  Diagnostic A2 full-depth L=N/2 ratio across N=64, 128, 256:
    N= 64 R_full=6: off0=12 (0.3750), mean=10.062 (0.3145), max=12 (0.3750)
    N=128 R_full=7: off0=14 (0.2188), mean=12.031 (0.1880), max=14 (0.2188)
    N=256 R_full=8: off0=16 (0.1250), mean=14.016 (0.1095), max=16 (0.1250)
```

**Why Attack 2B failed to refute C1 (and what caveats it exposed):**
- `R2_log > R2_lin` survives on Primary A1 for `offset_0`, `mean_shift`, and `max_shift` across EVERY non-dyadic test grid (`{1..32}`, `{2..32}`, odd `L`, prime `L`) and at `N = 256`. Global max across all 2,048 contiguous subregions is `6 <= 12`.
- Shift-averaged `mean_shift` achieves `R2_log = 0.9988..0.9997` with slope `0.650..0.678` bits per doubling of `L`, matching the exact asymptotic binary-tree Non-Adjacent Form (NAF) weight `2 * (1/3) * log2(L) = 0.6667 * log2(L)`.
- **Caveat 1 (TTN vs. MERA at `N = 64`):** Primary A1 at `R_full = 6` has `M_top = 1` and zero horizontal disentanglers, making it a pure binary tree (TTN) bounded by `R_full = 6` (`6/32 = 0.1875 <= 0.25`). Diagnostic A2 (actual disentangler MERA) saturates `2 * R_full = 12` at `L = 32` (`12/32 = 0.3750 > 0.25`, `mean = 0.3145 > 0.25` at `N = 64`) and crosses below `0.25` only for `N >= 128` (`0.2188` at `N = 128`, `0.1250` at `N = 256`).
- **Caveat 2 (Fixed-offset aliasing):** Single unaveraged fixed offsets exhibit binary-tree lattice aliasing (`offset = 0` gives `[1,1,1,2,1,2,1]` with `R2_log = 0.1380`; 10/64 fixed offsets fail `R2_log > R2_lin` on `{2,4,8,12,16,24,32}` and 2/64 fail on `{1..32}`). Cyclic shift averaging is necessary for a clean continuum RT measurement.

### 2D. Disconnected Subregions (`A = A_1 U ... U A_k`)

```text
--- 2D. Disconnected Subregions Attack (N=64, total L=32 split into k disjoint intervals) ---
   k  block_len  endpoints  A1_R2(off0/max)  A1_R6(off0/max)  A2_R2(off0/max)  A2_R6(off0/max)
   1         32          2        2 / 4            1 / 6            4 / 4           12 / 12
   2         16          4        4 / 8            2 / 10           8 / 8           20 / 20
   4          8          8        8 / 16           4 / 16          16 / 16          32 / 32
   8          4         16       16 / 24           8 / 24          32 / 32          48 / 48
  16          2         32       16 / 32          16 / 32          64 / 64          64 / 64
  32          1         64       32 / 32          32 / 32          64 / 64          64 / 64
```

**Scope boundary established:** For `k` disjoint intervals (`2 * k` boundary endpoints), worst-case min-cut scales as `O(k * R)` (saturating at `32` for A1 and `64` for A2 when `k = 32` alternating sites). Even `k = 2` antipodal intervals immediately double the `R_small = 2` worst-case cut from `4` to `8` (and A2 `R_full = 6` from `12` to `20`). C1 explicitly scopes its bound to **contiguous** (`k = 1`) subregions, so this documents an exact domain boundary rather than a refutation.

---

## Attack 3 (Attack C2): 100/1,000-Seed Shuffles, Random 3-Regular Expanders, and Local 1D Brick-Wall Feistel

### 3A. 100 Fresh Wire-Shuffled Seeds (+ 1,000-Seed Tail Audit)

```text
--- 3A. Wire-Shuffled Control Stress Test (100 fresh seeds + 1000-seed tail) ---
  Primary A1 N=64 R=2 ( 100 seeds): mean=22.330, std=2.429, min=16, max=28 | mean_ratio(off0/mean/max)=(11.16x/6.38x/5.58x) | min_seed_ratio(off0/mean/max)=(8.00x/4.57x/4.00x) | seeds<3x(off0/mean/max)=(0/0/0)
  Primary A1 N=64 R=2 (1000 seeds): mean=22.337, std=2.030, min=15, max=28 | mean_ratio(off0/mean/max)=(11.17x/6.38x/5.58x) | min_seed_ratio(off0/mean/max)=(7.50x/4.29x/3.75x) | seeds<3x(off0/mean/max)=(0/0/0)
  Primary A1 N=64 R=6 ( 100 seeds): mean=21.840, std=2.159, min=17, max=26 | mean_ratio(off0/mean/max)=(21.84x/5.18x/3.64x) | min_seed_ratio(off0/mean/max)=(17.00x/4.03x/2.83x) | seeds<3x(off0/mean/max)=(0/0/3)
  Primary A1 N=64 R=6 (1000 seeds): mean=21.824, std=2.149, min=14, max=28 | mean_ratio(off0/mean/max)=(21.82x/5.17x/3.64x) | min_seed_ratio(off0/mean/max)=(14.00x/3.32x/2.33x) | seeds<3x(off0/mean/max)=(0/0/23)
  Diag    A2 N=64 R=2 ( 100 seeds): mean=41.020, std=4.221, min=32, max=50 | mean_ratio(off0/mean/max)=(10.26x/10.26x/10.26x) | min_seed_ratio(off0/mean/max)=(8.00x/8.00x/8.00x) | seeds<3x(off0/mean/max)=(0/0/0)
  Diag    A2 N=64 R=2 (1000 seeds): mean=41.028, std=4.139, min=24, max=54 | mean_ratio(off0/mean/max)=(10.26x/10.26x/10.26x) | min_seed_ratio(off0/mean/max)=(6.00x/6.00x/6.00x) | seeds<3x(off0/mean/max)=(0/0/0)
  Diag    A2 N=64 R=6 ( 100 seeds): mean=44.940, std=3.819, min=34, max=56 | mean_ratio(off0/mean/max)=(3.74x/4.47x/3.74x) | min_seed_ratio(off0/mean/max)=(2.83x/3.38x/2.83x) | seeds<3x(off0/mean/max)=(1/0/1)
  Diag    A2 N=64 R=6 (1000 seeds): mean=45.190, std=3.739, min=34, max=58 | mean_ratio(off0/mean/max)=(3.77x/4.49x/3.77x) | min_seed_ratio(off0/mean/max)=(2.83x/3.38x/2.83x) | seeds<3x(off0/mean/max)=(3/0/3)
```

**Why Attack 3A failed to refute C2:** The preregistered C2 control averages over seeds (`mean = 22.33`, `5.58x` vs `max_shift` at `R = 2`; `mean = 21.84`, `3.64x` vs `max_shift` and `5.18x` vs `mean_shift` at `R = 6`), all decisively above `3.0x`. Even per single seed, `0/1000` seeds dip below `3.0x` at `R = 2` (`min = 3.75x`), and `0/1000` dip below `3.0x` against `offset_0` or `mean_shift` at `R = 6` (`min = 3.32x` vs `mean_shift`); only `3/100` (`23/1000` = `2.3%`) individual random permutations dip to `2.33x..2.83x` against worst-case `max_shift = 6` at `R = 6`.

### 3B. Sparse Non-Hierarchical Baselines: Random 3-Regular Expander (`|E| = 96`) & Edge-Matched Sparse (`|E| = 112`)

```text
--- 3B. Sparse Non-Hierarchical Baselines on N=64 (30 seeds each) ---
  Random 3-regular expander (|V|=64, |E|=96):
    Mean diameter=7.87 (range [7,9])
    Mean min_cut(L=[2, 4, 8, 12, 16, 24, 32]) = [5.93, 11.6, 21.87, 30.8, 37.6, 47.27, 49.0]
    L=32 across 30 seeds: mean=49.00, std=5.84, min=38, max=60, cut32/32=1.5312 (>> 0.25!)
    Fit (L<=32, N/2 concavity): R2_lin=0.912544 (slope=1.4745) vs R2_log=0.973103 (NOTE: L*(N-L) concavity makes R2_log>R2_lin despite volume law!)
    Fit (L<=16 = N/4 regime)  : R2_lin=0.992299 (slope=2.2780) vs R2_log=0.963006 -> R2_lin>R2_log=True
    Ratio at L=32 vs Primary MERA R=2 (off0=2, mean=3.5, max=4): 24.50x / 14.00x / 12.25x
    Ratio at L=32 vs Primary MERA R=6 (off0=1, mean=4.22, max=6): 49.00x / 11.61x / 8.17x
  Random edge-matched sparse (|V|=64, |E|=112):
    Mean diameter=6.23 (range [6,7])
    Mean min_cut(L=[2, 4, 8, 12, 16, 24, 32]) = [6.9, 13.17, 25.2, 34.8, 42.6, 53.5, 57.3]
    L=32 across 30 seeds: mean=57.30, std=4.76, min=48, max=68, cut32/32=1.7906 (>> 0.25!)
    Fit (L<=32, N/2 concavity): R2_lin=0.927353 (slope=1.7083) vs R2_log=0.973555 (NOTE: L*(N-L) concavity makes R2_log>R2_lin despite volume law!)
    Fit (L<=16 = N/4 regime)  : R2_lin=0.991453 (slope=2.5676) vs R2_log=0.964464 -> R2_lin>R2_log=True
    Ratio at L=32 vs Primary MERA R=2 (off0=2, mean=3.5, max=4): 28.65x / 16.37x / 14.32x
    Ratio at L=32 vs Primary MERA R=6 (off0=1, mean=4.22, max=6): 57.30x / 13.58x / 9.55x
  Wire-shuffled Primary MERA R=6 sweep (30 seeds, N=64):
    Mean min_cut(L=[2, 4, 8, 12, 16, 24, 32]) = [2.0, 3.83, 7.53, 10.87, 14.03, 19.37, 21.97], cut32/32=0.6865 (>> 0.25!)
    Fit L<=32: R2_lin=0.974885 vs R2_log=0.935466 | Fit L<=16: R2_lin=0.998859 vs R2_log=0.943142
```

**Why Attack 3B failed to refute C2:** Even with **strictly fewer edges** (`|E| = 96`) than Primary MERA (`112` at `R = 2`, `126` at `R = 6`), a random 3-regular expander exhibits extensive volume-law scaling (`slope = 2.28 bits/site` for `L <= N/4`, `cut(32) = 49.00`, `cut(32)/32 = 1.5312`), exceeding Primary MERA by `8.17x..49.00x`. Sparsity alone cannot explain MERA's sub-extensive bound. At the same time, this test proves that `R2_log > R2_lin` on `L <= N/2` can be triggered artificially by symmetric `L*(N-L)` concavity, making `min_cut(32)/32 <= 0.25` load-bearing.

### 3C. Local 1D Nearest-Neighbor Brick-Wall Feistel (Zero Tree Hierarchy) vs. MERA

```text
--- 3C. Local 1D Nearest-Neighbor Brick-Wall Feistel vs MERA (N=64) ---
  Topology                                      |  |V|   |E| Comp Diam d0_32 | cut(L=4..32) max_shift   | slope_max cut32/32
  ----------------------------------------------------------------------------------------------------------------------
  1D Brick-Wall Collapsed (alt) R=2             |   64    64    1   32    32 | [2, 2, 2, 2, 2, 2]       |  0.000000   0.0625
  1D Brick-Wall Collapsed (alt) R=6             |   64   192    1   32    32 | [6, 6, 6, 6, 6, 6]       |  0.000000   0.1875
  1D Brick-Wall Collapsed (alt) R=32 (full mix) |   64  1024    1   32    32 | [32, 32, 32, 32, 32, 32] |  0.000000   1.0000
  1D Brick-Wall Collapsed (ring) R=2            |   64   128    1   32    32 | [4, 4, 4, 4, 4, 4]       |  0.000000   0.1250
  1D Brick-Wall Collapsed (ring) R=6            |   64   384    1   32    32 | [12, 12, 12, 12, 12, 12] |  0.000000   0.3750
  1D Brick-Wall Spacetime TN R=2                |  256   256    1   66    66 | [4, 4, 4, 4, 4, 4]       |  0.000000   0.1250
  1D Brick-Wall Spacetime TN R=6                |  640   768    1   66    66 | [4, 8, 12, 12, 12, 12]   |  0.235294   0.3750
  1D Brick-Wall Spacetime TN R=32 (full mix)    | 3136  4096    1   66    66 | [4, 8, 12, 16, 24, 32]   |  1.000000   1.0000
  Primary MERA A1 R=2                           |  112   112    1   12    12 | [3, 4, 4, 4, 4, 4]       |  0.022059   0.1250
  Primary MERA A1 R=6 (full mix)                |  127   126    1   12    12 | [3, 4, 4, 5, 6, 6]       |  0.110294   0.1875
  Diagnostic MERA A2 R=2                        |  112   144    1   26    26 | [4, 4, 4, 4, 4, 4]       |  0.000000   0.1250
  Diagnostic MERA A2 R=6 (full mix)             |  127   189    1   11    11 | [6, 8, 8, 10, 10, 12]    |  0.191176   0.3750
  Standard Feistel B R=2                        |   64    64   32   -1     1 | [8, 16, 24, 32, 48, 64]  |  2.000000   2.0000
  Wire-shuffled 1D Brick-Wall Collapsed (alt) R=2 (100 seeds, L=32): mean=32.04, range=[24,42], ratio_vs_unshuffled(cut=2)=16.02x (proves R_small=2 alone is 1D locality!)
```

**Mechanism-specificity separation established:**
- At fixed `R_small = 2`, flat 1D nearest-neighbor brick-wall Feistel (zero tree hierarchy) ALSO yields constant `min_cut <= 2 * R_small = 4` (`[2..2]` or `[4..4]`, `slope = 0.000000`) and a `16.02x` wire-shuffle jump. Thus the fixed-depth `R_small = 2` area-law bound is a consequence of **1D spatial locality**, not uniquely of tree hierarchy.
- At full-system causal mixing depth, the two regimes separate cleanly:
  - **1D brick-wall** cannot causally couple antipodal sites `(0, 32)` in `R = log2(N) = 6` rounds (`diameter = 32` in boundary graph, light-cone span `<= 6 << 32`); reaching antipodal sites requires `R_mix = N/2 = 32` (`O(N)` depth), where spacetime min-cut becomes exact volume law `[4, 8, 12, 16, 24, 32]` (`slope = 1.0`, `cut(32)/32 = 1.0000`).
  - **Hierarchical MERA (`R_full = log2(N) = 6`)** achieves all-to-all causal connectivity in logarithmic depth (`diameter = 12` for A1, `11` for A2) while keeping exact min-cut logarithmically sub-extensive (`<= 6` for A1, `cut(32)/32 = 0.1875`; `<= 12` for A2).

### 3D. Topology B (Standard Feistel) Structural Audit

```text
--- 3D. Topology B (Standard Feistel R=2, N=64) Structural Audit ---
  All 32x64=2048 contiguous subregions satisfy exact min_cut == 2*L: True
  Non-contiguous antipodal-paired subset (L=32, {0..15} U {32..47}): min_cut=0 (32 disconnected K2 pairs!)
  Random 32-site subset on Topology B (100 seeds): mean=33.52, range=[20,48]
```

Every contiguous subregion `L in {1..32}` across all 64 cyclic shifts satisfies exact `min_cut = 2 * L` (`R2 = 1.000000`, `slope = 2.000000`), confirming C2. Note that Topology B's pinned 1-to-1 `(i, i + N/2)` matching has 32 disconnected `K_2` components (`min_cut = 0` on non-contiguous antipodal-paired subsets) and fewer edges (`64`) than Primary MERA `R = 2` (`112`), representing a conservative lower bound on dense half-to-half Feistel coupling.

---

## Final Verdict

**UNREFUTED**

All preregistered `P-004` falsifier criteria for **C1** and **C2** hold under clean-room dual-solver verification, exhaustive non-dyadic/prime `L` sweeps, cross-scale `N = 256` checks, 100/1,000-seed wire-shuffle stress tests, and sparser random 3-regular expander controls, subject to the six explicit scope boundaries and caveats documented above.
