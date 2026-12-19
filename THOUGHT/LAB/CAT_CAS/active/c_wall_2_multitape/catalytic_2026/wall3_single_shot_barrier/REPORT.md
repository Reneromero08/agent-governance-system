# C-Wall 3 Single-Shot Linear-Shift Barrier: Universal Telescoping Group-Algebra Lift & Exact (1 +/- o(1)) m log2 m Threshold

FRAME: unconditional_model_barrier
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: all-m telescoping group-algebra lift (Theorem a) and exact (1 +/- o(1)) m log2 m subspace-extremal barrier (Theorem b) for t = m + 1 single-shot linear-shift catalytic circuits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: closes the t = m + 1 single-shot linear-shift model (arbitrary unrestricted Boolean readouts); C-Wall 3 remains OPEN for t > m + 1 or nonlinear/adaptive mid-gates
Date: 2026-12-16

## 1. Exact replay

From the repository root:

```sh
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/wall3_single_shot_barrier/verify_telescoping_group_algebra_lift.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/wall3_single_shot_barrier/verify_extremal_mlogm_barrier.py
```

Both scripts are 7-bit ASCII, pure stdlib, zero sibling-module imports, and leave zero compiled binaries on disk.

## 2. Main theorems

1. **Theorem (a) -- Universal Telescoping Group-Algebra Lift (all m >= 2, all z >= 0, arbitrary subspace dimension d):**
   In `F_2[U]` (`U = W + V`, `(1 + e^p)^2 = 0`), for any rank-saturated 2D plane `K = span(u, v) subset E` with `z` zero slots `Z = {j_1, ..., j_z}` and `r + 1` active slots `I = {i_0, i_1, ..., i_r}` (`r = m - z`, `normal_rank_{F_2(s,t)}(sU + tV) = r`), define prefix sums `G_{k-1} = sum_{j<k} iota_{i_j}(u_{i_j})`, `H_{k-1} = sum_{j<k} iota_{i_j}(v_{i_j})` and prefix-shifted augmentation elements:
   ```text
   X_tilde_k = e^{G_{k-1}}(1 + e^{g_k}) = e^{G_{k-1}} + e^{G_k},
   Y_tilde_k = e^{H_{k-1}}(1 + e^{h_k}) = e^{H_{k-1}} + e^{H_k},
   P(s, t)   = prod_{k=1}^r (s X_tilde_k + t Y_tilde_k) = sum_{a=0}^r T_a s^a t^{r-a},
   T         = T_a * prod_{q=1}^z (1 + e^{iota_{j_q}(w_q)}) in F_2[H_ext].
   ```
   - Exact telescoping (`sum_k X_tilde_k = 1 + e^{G_r} in ker(Phi_{i_0})`) and nilpotency (`Z_k^2 = 0`) force `Phi_i(T) = 0` for every slot `i = 0..m`.
   - Since `m_V^{m+1} = 0` in `F_2[V]`, prefix-shift corrections vanish at top degree, yielding `pi(T) = sum_{x in F_2^m} e^x` identically.
   - Rules out arbitrary unrestricted Boolean functions `f_0, ..., f_m : F_2^s -> F_2` of any degree `<= s` for every odd-weight (degree-`m`) target `F`, including `AND_m(x)`. Generalizes verbatim to any `d`-dimensional rank-saturated subspace (including `d = 1` forbidden words).
   - Verified 137/137 planes across `m = 4` (84/84), `m = 5` (33/33), `m = 6` (8/8 across `z = 0,1,2`), `m = 7` (6/6), and `m = 8` (6/6) (`verify_telescoping_group_algebra_lift.py`).

2. **Theorem (b) -- Exact (1 +/- o(1)) m log2 m Subspace-Extremal Barrier:**
   - *Pigeonhole Left-Kernel Lemma:* Any `d`-dim subspace `L subset M_{n x m}(F_2)` of matrices of rank `<= n - 1` admits `lambda* != 0` with `dim(L_{lambda*}) >= d - n + 1`.
   - *Slot-Splitting Recurrence:* For 1D-locally-admissible subspaces of `E_n^{(m)}`, `f(1, m) = m`, `f(2, m) = 2m`, and for `3 <= n <= m`:
     `f(n, m) >= max(f(n - 1, m), (m - n + 1) + f(floor(n / 2), m))`.
   - Combined with Theorem (a) and the shortened extended-Hamming tensor product `C_extHam (x) F_2^m`, the minimum dirty width `s_Bool(m)` of any `t = m + 1` single-shot linear-shift catalytic circuit for `AND_m` with arbitrary unrestricted Boolean readouts satisfies:
     `m floor(log2(m+1)) - m + floor(log2(m+1)) + 1 <= g(m, m) <= s_1D(m) <= s_2D(m) <= s_Bool(m) <= m ceil(log2(m+1))`,
     proving `lim_{m -> inf} s_Bool(m) / (m log2 m) = 1`.
   - Verified (`verify_extremal_mlogm_barrier.py`, `2.32s`): 380 Pigeonhole inequalities, exact closed forms for `k = 2..11`, asymptotic table to `m = 1023` (`ratio = 0.901075`), and explicit witnesses `m = 3` (`d=3, s=6`), `m = 4` (`d=6, s=10`), `m = 5` Hexacode (`d=12, s=13`, exact `D_5` `STATUS SAT` via `i7_d5_solver.c`), and `m = 6` (`d=18, s=18`).

## 3. Limits

This permanently closes `s = O(m)` in the `t = m + 1` single-shot linear-shift model (arbitrary Boolean readouts), proving Hypercube Lucas-Frobenius `H_k` (`s = m log2(m+1)`) is asymptotically optimal to leading constant 1. C-Wall 3 remains `OPEN` for `t > m + 1` linear shifts and nonlinear/adaptive mid-gates.
