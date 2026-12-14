# EIGEN_BUDDY Frontier Benchmarks (`R1`, `R2`, `R4`, `R5`, `vr`-init, and Differential CATVM Bridge)

Self-contained, deterministic CPU benchmarks answering the open targets in [ROADMAP.md](../../ROADMAP.md) and [HORMIGUA-20261214010800](../../../../_refactor/handoffs/HORMIGUA-20261214010800.md) without modifying any pinned source files (in particular `core/attention.py` remains untouched at SHA-256 `a606fbba...`).

## Summary of verified results

1. **`R1 + R5` Zero-Lookup Arithmetic & `vr`-Init Ablation (`r1_r5_arithmetic.py`, `r1_r5_results.json`)**
   - Strictly disjoint `(a, b, op)` train/test splits (`2,880 / 720`, zero `mul_table`, zero `op_scale`/`op_bias`), plus unseen operand extrapolation `31..40` (`400` cases).
   - Reproduces legacy multiplication collapse (`M0`: `* = 33.9%`, overall `54.7%`).
   - Fixing the isolated `core/attention.py:148` `('vr', self.vi)` typo alone jumps `M0 -> M0b` by **+12.1 pp** (`54.7% -> 66.8%`) and `M2 -> M2b` `*` by **+15.7 pp** (`51.5% -> 67.2%`).
   - Exposing `si = Im(Q K†)` + log-phase encoding (`M4`, `22,979` params — 38% fewer than real-only `M6` at `37,249`) reaches **94.0%** held-out (`* = 79.5%`, `+ = 97.9%`, `- = 98.3%`, `/ = 99.4%`) and **96.0%** zero-shot extrapolation on unseen `31..40` multiplication vs **2.0%** for matched real-only `M6` (**+94.0 pp**). Honest limit: held-out `1..30` `*` at 60 epochs is `79.5%` (still short of `R1`'s `>= 90%` in-dist threshold).
2. **`R2` Unseen Prime Moduli `23..59` (`r2_unseen_moduli.py`, `r2_results.json`)**
   - Trained strictly on `mod 2..19`, tested zero-shot on unseen primes `23, 29, 31, 37, 41, 43, 47, 53, 59` with zero Python `%` in the model or decoder.
   - Legacy discrete `nn.Embedding` (`C0`): `0.0%` (`add`).
   - Continuous `U(1)` winding-phase `NativeEigenCore` (`C1`, `28,932` params): **`94.4%`** on `(a + b) mod m` (clearing `R2`'s `>= 90%` threshold!), **`88.4%`** on `(a - b) mod m`, **`84.5%`** on `(2a + b) mod m`, beating matched real-only attention (`C2`, `37,314` params) by **+39.1 pp**, **+30.4 pp**, and **+19.2 pp** respectively (via complex bilinear `za * zb` / `za * conj(zb)` interference on `S^1`).
3. **`R4` Directional `Df` Stability Across 100 Cycles (`r4_df_stability.py`, `r4_results.json`)**
   - Confirms `KNOWN_LIMITATIONS.md` §4: raw (`-16.69%`) and global per-vector phase noise (`-16.34%`) both collapse directional `Df`, while per-dimension phase jitter (`-1.04%`) and orthogonal mean-repulsion (`-6.46%`) stay within the `<= 10%` target.
4. **Differential Arbitrary-Dirty-State CATVM -> EIGEN_BUDDY Bridge (`catvm_differential_bridge.py`, `catvm_diff_results.json`)**
   - Upgrades `CATVM-01` across 64 randomized dirty starting tapes `x in F_103^12` at `depth = 64` (256 stages/arm) using Cook-Pyne two-offset public differencing (`+e_0`, `-e_0` vs `0`).
   - Produces strictly equal-magnitude antipodal outputs (`-9` vs `+9`), 100% invariant across all 64 dirty states (`64/64` SHA-256 restoration, `64/64` intermediate mutation, `64/64` start-state match).
   - Native `MultiHeadComplexAttention` separates **64/64** pairs; all 6 negative controls kill cleanly (raw single-read sign rate `0.5625`, mismatched-start hit rate `0.0156`, omitted inverse rejected `64/64`, real-only / mag-only / zero-phase controls all tied).

## Reproduce

From `THOUGHT/LAB`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/catvm_differential_bridge.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r4_df_stability.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r2_unseen_moduli.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r1_r5_arithmetic.py
```
