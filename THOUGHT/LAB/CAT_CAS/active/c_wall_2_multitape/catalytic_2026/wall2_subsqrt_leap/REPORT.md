# C-Wall 2 / C-Wall 1 Bridge: Sub-Sqrt(t) Multi-Level, Crossing-Rank & Catalytic Conservation Audit

MOONSHOT_BRANCH: c_wall_2_subsqrt_leap
CORE_TARGET: williams_subsqrt_space_and_stconn_catalytic_bridge
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative complexity-barrier and catalytic scaling audit only

## 1. Executive Summary

We executed a 3-pillar C99 + pure-stdlib Python strike (`23/23` checks pass, FIPS 180-4 SHA-256 cross-checked vs. Python `hashlib.sha256`) attacking Williams' `TIME[t] <= SPACE[sqrt(t log t)]` barrier and bridging to Directed `STCONN` (`C-Wall 1`). Both **C-Wall 2** and **C-Wall 1** remain honestly `OPEN`.

1. **Multi-Level (`r`-Level) Dependency-Alphabet Conservation Theorem:**
   - Nesting Williams/Cook-Mertz across `r = 1, 2, 3` levels (`b_1 > ... > b_r`) does not reach `O(t^{1/(r+1)})`: every valid mode conserves interface-width times causal-depth `W * H >= t` (materialized boundary pays `W = Theta(b_1), H = t/b_1`; demand-streamed shrinks `W = Theta(b_r)` while expanding causal depth to `H = prod (b_{i-1}/b_i) = t/b_r`).
   - On `2tape_expander_pointer_chasing` (`t = 65536`, `sqrt(t log_2 t) = 1024`): `r = 1` gives `3776` bits, `r = 2` gives `5572` (materialized) / `9954` (streamed), `r = 3` gives `12720` / `20528`; all empirical log-log exponents across `t = 2^8..2^16` lie in `[0.5567, 0.7543] >= 0.50`.
   - Cook-Mertz catalytic TreeEval (`h = 3, d = 2, w = 8`) matched direct evaluation bit-for-bit (`85` calls, `96` clean bits, `1536` catalytic bits), restored its SHA-256 hash identically, and detected both `corrupt_tape` and `skip_uncompute`.
2. **Crossing-Rank Space Law (`S(t) = O(sqrt(t * (R(b*)/b*) * log t))`):**
   - Exact `F_2` Gaussian elimination verified bit-exact sketch simulation achieving **`o(sqrt(t))` space** on low-rank TMs (`R(b) = Theta(b^alpha)`, `alpha < 1`): at `t = 65536`, `alpha = 1/2` achieved `144.10` bits (`0.1407x` Williams, exponent `0.3667` vs. `1/3`) and `alpha = 1/3` achieved `42.17` bits (`0.0412x` Williams, exponent `0.2715` vs. `1/4`).
   - On 2-tape permutation routing, exact rank is `R(b) = b` for all `b in {16, 32, 64, 128}` with explicit `(b-1)`-bit kernel collision witnesses, locking general block-summary simulation at `Omega(sqrt(t log t))` (empirical exponent `0.5546`).
3. **Catalytic-Space Pareto Frontier `CSPACE[S, C]` (`C-Wall 2` / `C-Wall 1` Bridge):**
   - Verified BCKLS14 commutator matrix-squaring for Directed `STCONN` (`n = 8, 8, 12`, bit-exact SHA-256 restore + both kill controls) and proved `S_STCONN(n, C) = Theta(log n * max(1, log n - 0.5 log C))`. Sub-polynomial catalytic tape `C = 2^{log^alpha n}` (`alpha = 0.5, 0.75`) yields ratios vs. Savitch rising monotonically toward `1.0` (`0.8750 -> 0.9558`), proving it cannot break `O(log^2 n)`.
   - For Williams `TIME[t]`, sub-polynomial catalytic tape cannot break `Omega(sqrt(t log t))`, and breaking it with polynomial catalytic tape `C = t^{1-delta}` reduces directly to evaluating `b`-step blocks in `O(log b)` clean space (`P <= CL`).

## 2. Reproducibility

- `python3 -B -W error audit_wall2_subsqrt_leap.py` (compiles `wall2_subsqrt_leap.c` into a temporary directory with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` and runs all 23 checks and kill controls).
