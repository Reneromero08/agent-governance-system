# C-Wall 3 Constructive Attack: Sub-4 Commutator Amortization & Amortized Multi-Level Block-Odometer TreeEval

MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
CORE_TARGET: C-Wall 3 (Constructive Sub-4 Commutator Amortization & Amortized Block-Odometer TreeEval)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 sub-4 shared-operand commutator, minimal word search, and amortized block-odometer TreeEval audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 3` targeting both pinned obstructions blocking `TreeEval in L` (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall3_attack.py` passes all checks under `-B -W error` across all `62` live configurations with 100% exact root, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 3 remains `OPEN`**, with two exact constructive results and two closed barriers:

1. **Mechanism 1 -- Shared-Operand `UT_3(GF(2^8))` Batching & Exhaustive Sub-4 Minimal Word Search (`pillar1_sub4_commutator_algebra.c`):**
   - Evaluating a shared operand `A` once into a catalytic register across `m` products reduces leaf calls from `m * 4^D` to `4^D + (m - 1) * 2^D` across `14/14` live configs (`h = 2..5`, `b = 8..32`, `d = 1..4`, `D = d*h <= 10`, 100% exact root + SHA-256). Single-layer amortized branching drops from `4.0` to `2.0 + 2/m` (`2.25` at `m = 8`); best observed multi-layer effective branching is `2.7455` (`6.5641x` reduction), and maximum call reduction is `7.9457x` (`h = 5, b = 32, d = 2, m = 8`).
   - Exhaustive zero-ancilla word search constructively proves minimal unshared bilinear catalytic word length is strictly `4`: `0/36` (len 2), `0/216` (len 3), `18/1,296` (len 4) over `UT_3(GF(2^8))`; `0/64` (len 2), `0/512` (len 3), `32/4,096` (len 4) over `SL_2(GF(5))`.
2. **Mechanism 2 -- Amortized Multi-Level Block-Odometer TreeEval on Opaque Tapes (`pillar2_amortized_block_odometer_treeeval.c`):**
   - Across `28/28` live `GF(4)` Gray-code Fermat-sum runs (`h = 2..8`, `b = 8..64`, 100% exact root + odometer zeroing + SHA-256), packing `k = floor(b / ceil(log_2 p))` levels into one shared `O(b)`-bit clean block-odometer collapses clean space to `O(b)` (eliminating `h log b`) whenever `h <= k` (`7/24` prime-scaling configs, e.g., `h <= 9` at `b = 64, p = 67`). For `h > k`, opaque-tape loop-state entropy `log_2(p^h) = h log_2 p` forces `Omega(h log b)` clean bits.
3. **Mechanism 3 -- Hybrid Verifier & Kill Controls (`pillar3_hybrid_sub4_odometer_verifier.c`):**
   - `20/20` hybrid configs (`h = 4..8`, `b = 8..64`) verified bit-exact with `C99 == Python hashlib.sha256`, achieving up to `1.3333x` clean-space reduction vs. Cook-Mertz and `8,192.0x` call reduction vs. pure `4^{2h}`; `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall3_attack.py`
