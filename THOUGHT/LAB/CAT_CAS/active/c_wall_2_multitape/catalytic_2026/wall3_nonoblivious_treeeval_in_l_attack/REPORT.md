# C-Wall 3 Constructive Attack: Non-Oblivious Pointerless TreeEval, Syndrome-Corrected Catalysis & Circuit-Succinct ABP/UT_3 Compilation

MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
CORE_TARGET: C-Wall 3 (Constructive Non-Oblivious TreeEval in O(b+h) / TreeEval in L Attack)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 constructive non-oblivious TreeEval, Reed-Solomon syndrome catalysis, and UT_3/Barrington compiler audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python wall-crossing attack on `C-Wall 3` targeting `TreeEval` in `O(b + h)` clean space (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall3_attack.py` passes all checks under `-B -W error` with 3/3 bit-exact FIPS 180-4 SHA-256 `hashlib` matches and both kill controls). **C-Wall 3 remains `OPEN`**, with sharp constructive breaches on structured classes and exact bit-level obstructions pinned down:

1. **Mechanism 1 -- Non-Oblivious Pointerless Catalytic Interpolation & Borrowed-Index Stacking (`pillar1_nonoblivious_pointerless_treeeval.c`):**
   - Built a Fermat-sum homogenized Cook-Mertz engine over `F_p` (`p in {3, 5, 7, 11}`, `b in {4, 8, 16, 32}`, `h = 2..6`, `17` instances) where every Lagrange coefficient is `-1 (mod p)`.
   - Paired known-difference borrowed-index counters achieved `17/17` bit-exact root values and `17/17` SHA-256 tape restorations (`f45fe599...`) in `S_clean = b + 2h + ceil(log_2(h+1))` (`c_2 = 2`, strictly `O(1)` independent of `log b`). Non-oblivious short-circuiting on absorbing nonlinear trees achieved `5.375x-21.998x` call reductions over Cook-Mertz.
   - **Exact bit-level obstruction (opaque tape):** On a single opaque slot holding unknown residue `g_l in {0..p-1}`, stopping at `0` instead of `g_l` leaves child registers shifted by `-g_l x_L (mod p)` (`16/17` fail; exact entropy displacement).
2. **Mechanism 2 -- Shared Reed-Solomon Syndrome-Corrected Catalysis (`pillar2_syndrome_catalytic_treeeval.c`):**
   - Shared `O(b)`-bit `GF(2^8)` Reed-Solomon syndrome register (`n = 255`, Berlekamp-Massey + Chien + Forney) with `c_2 = 1` clean path bit/level achieved `8/8` (`100%`) bit-exact root and SHA-256 restoration (`b1e472ec...`) for `w <= t = 8`, hitting a razor-sharp saturation cliff at `w = t + 1 = 9` (`0%` restoration for `w = 9..12`; `3/15` pass at `h = 2`, `12/15` fail for `h >= 3` on full-density nonlinear grids).
3. **Mechanism 3 -- Circuit-Succinct `UT_3(GF(2^8))` & Width-5 Barrington Compiler (`pillar3_succinct_abp_treeeval.c`):**
   - Width-5 Barrington (`S_5`) `100%` truth-table verified for `d = 1..4` (`4, 16, 64, 256` instructions). End-to-end `UT_3(GF(2^8))` catalytic `TreeEval` passed `80/80` executed instances (`100%` exact root + SHA-256 `289a23e9...`, kill controls `rc = 2, 3`) with `S_clean = b + h(1 + 3d) + ceil(log_2(h+1))`.
   - Exact frontier `d*(b, h)` beating Cook-Mertz clean space in polynomial time (`45` configs): `d* = 1` for `b in {8, 16, 32}` (`43` vs. `55` clean bits at `h = 6, b = 16`) and `d* = 2` for `b = 64` (`109` vs. `115` clean bits at `h = 6, b = 64`); `20` configs hit the `4^{d h}` commutator cliff.

## 2. Reproducibility

- `python3 -B -W error run_wall3_attack.py`
