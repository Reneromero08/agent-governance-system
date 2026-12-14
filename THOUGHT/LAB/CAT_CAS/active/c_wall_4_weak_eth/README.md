# C-Wall 4 (Weak ETH) & Sub-KS Higher-Order Cavity Strikes

**FRAME:** exploration
**CARRIER:** catalytic_tape
**MOONSHOT_BRANCH:** branch_3_wall4_weak_eth_and_sub_ks
**CORE_TARGET:** `C-Wall_4_Weak_ETH_and_MISSION_MOONSHOT_below_KS_3SAT`
**BRANCH_STATUS:** OPEN

Mission-locked strikes attacking `C-Wall 4` (Family 378's `2^{O(n / sqrt(log n))}` Weak ETH
ceiling) and `MISSION_MOONSHOT.md` Tier 5 #1 (coupled `GF(2)` parity collapse + higher-order
3-partition Kikuchi `K_2` cavity operators on below-Kesten-Stigum Barthel 3-SAT).

*(Status note: NOT a crossing claim of Weak ETH or sparse `m = 4.26 n` spinodal collapse.)*

## Files

- `wall4_weak_eth_spectral_killcheck.py` -- Pure-stdlib audit of Family 378's `M_0 = V_0 f(W_0)`:
  proves Chebyshev degree-2 oscillation improves constants (`4` shells vs `3`), while ANY
  degree-`d` polynomial fixes at most `2d` shells -> `d / sqrt(Q) >= 1.125`, locking `1 / sqrt(log n)`.
- `wall4_nonproduct_code_bound.py` -- Field-independent upper-triangular rank lower bound
  proving ANY non-product code `A subset {0,1}^Q` with `d_min > R_max` forces
  `rank(I - M_0) >= N(N - 1)/2 = (1/2 - 1/(2N)) * D` over every field.
- `sub_ks_kikuchi_k2_strike.py` -- Zero-witness-access coupled solver on Barthel 3-SAT strictly
  below pairwise KS: `GF(2)` parity solves `p_0 = 0.250` (`n = 800, 1500`) in `< 1s` with `0` unsat;
  true 3-partition Kikuchi `K_2` solves noisy `p_0 = 0.170..0.250` one-shot (`var_ov = 1.0000`,
  `raw_unsat = 0`, ZERO CDCL) at `m = 1.2 n^{3/2}` where both pairwise Bethe and `GF(2)` fail,
  and maps the honest `m = Omega(n^{3/2})` collapse on sparse `m = 4.26 n`.
- `matrix_free_kikuchi_scaling.py` -- Matrix-free `O(n^2)`-memory 3-partition Kikuchi `K_2`
  scaling (`(K_2 Y) = sum_a [0.5<A_a,Y>A_a + 2 A_a Y A_a - 3 A_a^2*Y]`) hitting `var_ov = 1.0000`,
  `raw_unsat = 0` up to `n = 500` (`m = 13,416` clauses), plus direct `K_2` vs `K_3` verification
  on `n = 28` (`2.77x` degree boost at `8.67x` space).
- `kikuchi_torus_vs_z3_benchmark.py` -- 5-arm zero-cheat race on noisy sub-KS Barthel 3-SAT
  (`p_0 = 0.240`, `m = 0.26 n^{1.5}`, `alpha = 4.5..6.4`, `n = 300..600`): coupled Matrix-Free
  Lanczos Kikuchi `K_2` -> 3-body `T^n` phase-torus cavity lock `H_3(theta) = -sum cos(th0+th1+th2-phi_c)`
  with SHA-256 catalytic tape restoration solves **`4/4`** (`0` unsat, `mean_ov = 0.9932`) vs
  external C++ `Z3` (`1/4` at `10s` timeout), `K_2` alone (`1/4`), `GF(2)` (`0/4`), unseeded `T^n`
  (`0/4`), and pairwise+`T^n` (`0/4`), plus honest below-Kikuchi-KS failure at `p_0 = 0.200, c = 0.26`.

## Verification Commands

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/wall4_weak_eth_spectral_killcheck.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/wall4_nonproduct_code_bound.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/sub_ks_kikuchi_k2_strike.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/matrix_free_kikuchi_scaling.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/kikuchi_torus_vs_z3_benchmark.py
```
