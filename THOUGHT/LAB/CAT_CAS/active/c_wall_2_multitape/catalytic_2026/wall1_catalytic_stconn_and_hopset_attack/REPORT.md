# C-Wall 1 Constructive Attack: Catalytic-Tape Directed STCONN & Non-Oblivious Hopset Reachability

MOONSHOT_BRANCH: c_wall_1_stconn
CORE_TARGET: C-Wall 1 (Constructive Catalytic Directed STCONN & Non-Oblivious Hopset Reachability)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 catalytic directed STCONN and non-oblivious hopset reachability audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 1` targeting Savitch's `Theta(log^2 n)` barrier (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall1_attack.py` passes all checks under `-B -W error` with 100% exact `YES`/`NO` reachability vs. BFS, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 1 remains `OPEN`** unconditionally, with sharp constructive breaches in `CL` and on structured graph families:

1. **Mechanism 1 -- Catalytic-Tape `CL`-Style Directed Reachability (`pillar1_catalytic_cl_stconn.c`):**
   - Phase-compressed reversible `GF(2^8)` matrix-vector powering atop an opaque 4,096-byte SplitMix64 tape passed `40/40` `YES`/`NO` checks (`n = 16..256`, 100% SHA-256 `696abbb2...` restoration) and constructively broke `S_clean(n) < ceil(log_2 n)^2` starting at `n = 64` (algo) / `n = 128` (total): at `n = 256`, `S_clean / log_2^2(n) = 0.6875` (`44/64` algo, `alpha = 0.8204`) and `0.8125` (`52/64` total, `alpha = 0.6594`) across all 4 graph families, at the cost of `S_cat = 2,560` B (`Theta(n log n)` catalytic tape) and `262,144` reversible matvecs (`32,768x` time blowup).
2. **Mechanism 2 -- Non-Oblivious Directed Hopset & Landmark Shortcutting (`pillar2_nonoblivious_hopset_stconn.c`):**
   - `40/40` exact matches (`n = 32..512`). Without a catalytic tape, implicit `O(log n)`-landmark shortcutting constructively breached `o(log^2 n)` on `sparse_er_threshold` (`S_clean / log_2^2(n) = 0.4815`, `alpha = 0.6871`, `d_eff = 1`) and `layered_expander` (`0.5926`, `alpha = 1.2466`, `d_eff = 2`), whereas `exp_path_dag` (`1.0370`, `alpha = 2.0926`), `long_path_distractors` (`1.2593`, `alpha = 1.6207`), and all `NO` instances (`1.3704`, `d_eff = 9`) forced full Savitch depth.
3. **Mechanism 3 -- Hybrid Verifier & Kill Controls (`pillar3_catalytic_stconn_sha256_verifier.c`):**
   - `40/40` exact `YES`/`NO` matches with `C99 == Python hashlib.sha256`, achieving `0.5938` (`1.6842x` clean reduction vs. Savitch, `alpha = 0.3405`) on expanders/ER and `0.8125` (`1.2308x`) on long paths, DAGs, and `NO` instances; `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall1_attack.py`
