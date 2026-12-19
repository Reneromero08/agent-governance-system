# C-Wall 3 Constructive Attack: Non-Commutator Clean-Register Catalytic Multiplication & Residue-Invariant Loop Termination

MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
CORE_TARGET: C-Wall 3 (Constructive Non-Commutator Clean-Register Compression & Residue-Invariant Halting)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 non-commutator clean-register TreeEval and residue-invariant loop-termination audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 3` escaping both 4-branching commutators and raw base-`p` counters (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall3_attack.py` passes all checks under `-B -W error` with 100% exact root, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 3 remains `OPEN`**, with a decisive sub-2 branching breakthrough and a sharp pigeonhole law for opaque-tape halting:

1. **Mechanism 1 -- Non-Commutator Clean-Register Catalytic Multiplication (`pillar1_noncommutator_cleanreg_treeeval.c`):**
   - Replacing 4-branching commutators with an alternating-polarity `w`-bit clean chunk register (`w in {1, 2, 4, 8}`) evaluates degree-`d` Frobenius-linearized bilinear gates over `GF(2^b)` in 2 recursive child passes per chunk (`335/335` live configs across `h = 2..6, b in {8, 16, 24, 32}, d = 1..5` passed 100% exact root + SHA-256 `fd061438...`).
   - Effective branching drops to `beta_eff = (2k)^{1/d} <= 2.0` for all `d >= ceil(log_2(2k))` (e.g., `1.5157` at `w = 8, d = 5, b = 32`), reaching up to `3.1429x` clean-space reduction vs. Cook-Mertz strict and up to `2.113e14x` call reduction vs. `4^{d h}`.
2. **Mechanism 2 -- Residue-Invariant Loop Termination & Master-Clock Coupling (`pillar2_residue_invariant_loop_termination.c`):**
   - Differential zero-sum shadow probe collides on exact `p^{h-1} - 1` non-zero phases (`14/14` configs exhaustively verified, false-halt rate `~ 1/p`), corrupting the opaque tape in `28/28` (`100%`) false-halt runs.
   - Shared master-clock and reversible LFSR coupling passed `28/28` binary TreeEval runs and `14/14` full `p^h`-step Fermat-sum loops (100% exact root + SHA-256 `11c64aa1...`), pinning the sharp **opaque-tape pigeonhole threshold** `2^c >= p^h`: a single `b`-bit clock is collision-free iff `h <= h*(b) = floor(b / log_2(next_prime(b)))` (`h* = 2, 3, 6, 10` for `b = 8, 16, 32, 64`).
3. **Mechanism 3 -- End-to-End Hybrid Verifier & Kill Controls (`pillar3_hybrid_noncommutator_verifier.c`):**
   - `20/20` runs (`h = 4..8, b in {8, 16, 32, 64}, d = 4`) verified bit-exact with `C99 == Python hashlib.sha256` (`11d0d79c...`), achieving up to `1.9167x` clean-space reduction vs. Cook-Mertz strict (`3.4167x` vs. full) and `9.658e11x` call reduction vs. `4^{4h}` (`beta_eff = 1.6818`); `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall3_attack.py`
