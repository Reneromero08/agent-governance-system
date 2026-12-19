# C-Wall 1 Moonshot Leap: Directed-Laplacian Preconditioned Refinement, Szegedy Quantum Walk & Belovs Span-Program STCONN

MOONSHOT_BRANCH: c_wall_1_stconn
CORE_TARGET: C-Wall 1 (Directed STCONN / Directed-Laplacian Refinement & Quantum Walk)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 directed-Laplacian iterative refinement, Szegedy quantum walk, and catalytic STCONN audit only

## 1. Executive Summary

We executed a three-pillar C99 + pure-stdlib Python moonshot leap on `C-Wall 1` (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall1_directed_laplacian_and_quantum_stconn_leap.py` passes all independent checks under `-B -W error` with Python Gaussian elimination, `cmath` statevector, and FIPS 180-4 SHA-256 `hashlib` cross-checks plus both kill controls). **C-Wall 1 remains `OPEN`**, with three sharp findings:

1. **Pillar 1 -- Directed-Laplacian Preconditioned Refinement, GMRES/Arnoldi & Savitch (`pillar1_directed_laplacian_refinement.c`):**
   - Independent Python Gaussian elimination cross-check (`n = 8, 12`, 8 cases): max hitting-time error `7.11e-15`, max damped YES/NO reachability error `4.57e-14`.
   - **Non-Normal Directed-Laplacian Precision-Condition Conservation Law (`n = 8..48`):** On `hard_stconn_reset`, `log_2 kappa_2(L)` scales linearly at `1.0582` bits/vertex (`8.80` at `n = 8` -> `51.21` at `n = 48`), and minimum YES/NO separation precision scales at `0.9288` bits/vertex (`42` bits theoretical / `48` bits empirical at `n = 48`). Eulerian-preconditioned Richardson blows up (`1.01e+12` residual at `n = 48`) and full GMRES exhausts all `n - 1 = 47` iterations while losing accuracy in IEEE-754 double, whereas Savitch stays invariant at `ceil(log_2 n)^2 = 36` space bits.
2. **Pillar 2 -- Exact Statevector Szegedy Quantum Walk & Directed Belovs Span-Program (`pillar2_szegedy_quantum_stconn.c`):**
   - Independent Python `cmath` cross-check (`n = 8`, step `20`, all 4 families): max complex amplitude error `1.73e-15`; max unitarity drift across `n = 8..16` is `2.75e-13`.
   - Standard bipartite absorbing Szegedy walk localizes completely (`peak_hit = 0.0`) on `hard_stconn_reset` and `layered_dag_backedge`. The stationary-dual Szegedy walk (`W_dual = R_B* R_A` using exact time-reversed `P*`) restores propagation (`peak_hit = 0.4122` at `n = 16`) and gives an exact quadratic factor over classical random walks: classical `log_2(T_C)` slope `1.0017`/vertex (`98,300` at `n = 16`) vs. Szegedy inverse phase gap `log_2(1/Delta_Szegedy)` slope `0.5008`/vertex (`244.80`, `401.56x` reduction at `n = 16`) and directed stationary Belovs witness slope `0.5004`/vertex (`239.97` at `n = 16`), confirming an exponential `2^{n/2}` barrier.
3. **Pillar 3 -- Catalytic-Space Directed-Laplacian & Szegedy Evaluator (`pillar3_catalytic_laplacian_stconn.c`):**
   - Bit-exact C99 FIPS 180-4 SHA-256 equals Python `hashlib.sha256` (`e7e9089021092c1949f973df6ac8da08ae22aae3bba7df23bd67fdde12409151`).
   - Global max error `6.99e-15` (Laplacian) and `4.92e-14` (Szegedy) across `n = 8, 12, 16`, achieving `64.0x` clean-space compression vs. statevector and `8,224.0x` vs. dense operator (`64 B` vs. `526,336 B`) at `n = 16`; kill controls fail cleanly (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).

## 2. Reproducibility

- `python3 -B -W error run_wall1_directed_laplacian_and_quantum_stconn_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
