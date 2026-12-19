# C-Wall 1 Moonshot Leap: AKMPSV20 Derandomized-Squaring Eulerian Solvers, Sinkhorn Precision Conservation & Nisan/INW/Hoza ROBP PRGs

MOONSHOT_BRANCH: c_wall_1_stconn
CORE_TARGET: C-Wall 1 (Directed STCONN in o(log^2 n) Space / AKMPSV20 & ROBP PRGs)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 derandomized-squaring, Sinkhorn scaling, ROBP PRG, and catalytic STCONN audit only

## 1. Executive Summary

We executed a three-pillar C99 + pure-stdlib Python moonshot leap on `NL <= DSPACE(log^{2-eps} n)` (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall1_eulerian_prg_stconn_leap.py` passes all independent checks under `-B -W error` with FIPS 180-4 SHA-256 `hashlib` cross-checks and both kill controls). **C-Wall 1 remains `OPEN`**:

1. **Pillar 1 -- AKMPSV20 Derandomized Squaring & Directed-to-Eulerian Precision Conservation (`pillar1_eulerian_sinkhorn.c`):**
   - `7/7` (`100%`) BFS exactness across `n = 8..64` on `eulerian_expander`, `regular_cycle_chords`, `near_eulerian_sc`, and `layered_dag_backedge` (`log_2 kappa_Euler in [0, 1.32]`), vs. `0/7` on `broken_biased_cycle` (`log_2 kappa = 100.85`) and `hard_stconn_reset` (exact `log_2 kappa_Euler(G) = n - 1` to `0.00e+00` error across all 7 sizes).
   - `eps`-teleportation caps `log_2 kappa_Euler` at `10.0-10.6` bits (`n = 64`) but collapses the YES/NO reachability soundness gap to `1.532e-4` (`eps = 0.01`) and `2.366e-4` (`eps = 1/n`).
2. **Pillar 2 -- Nisan / INW / Hoza-Style `ROBP` PRGs (`T = 64, n = 8..48`, `pillar2_roBP_prg_stconn.c`):**
   - `18/18` (`100%`) exact `STCONN` on polynomial-mixing / Eulerian digraphs with Hoza-style seed length `s_Hoza = 8.2 -> 20.9` bits (`O(log^{3/2} n)`) vs. `s_Nisan = 60.0 -> 77.8` bits (`O(log^2 n)`).
   - On `hard_stconn_reset`, exact hitting probability collapses from `2.111e-1` (`n = 8`) to `6.750e-14` (`n = 48`), driving Hoza-style to `0.0` by `n = 24` and Nisan to `0.0` by `n = 48`, forcing all three PRG seed lengths to `Omega(n log n)` (`263.1-338.0` bits at `n = 48`).
3. **Pillar 3 -- Hybrid Catalytic + AKMPSV20 Engine (`pillar3_catalytic_eulerian.c`):**
   - `20/20` runs bit-exact FIPS 180-4 SHA-256 + `hashlib` tape restoration (`e9c98b89...64b1`), achieving up to `43.57x` clean-space compression (`94` clean bits vs. `4,096` borrowed at `n = 32`) on Eulerian/near-Eulerian graphs while hitting an immediate space-precision cliff at `n = 8` on `hard_stconn_reset`; both kill controls fail cleanly (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).

## 2. Reproducibility

- `python3 -B -W error run_wall1_eulerian_prg_stconn_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
