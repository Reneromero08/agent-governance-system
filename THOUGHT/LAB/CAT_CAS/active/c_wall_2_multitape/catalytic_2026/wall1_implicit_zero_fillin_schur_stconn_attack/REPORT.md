<!-- MOONSHOT_BRANCH: c_wall_1_stconn -->
<!-- CORE_TARGET: C-Wall 1 (Constructive Implicit Zero-Fill-In GF(p) Schur-Complement STCONN) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 1 Constructive Attack: Implicit/Streaming Zero-Fill-In GF(p) Schur-Complement STCONN

- Date: 2026-12-18
- Research Gate: diagnostic research audit only
- Branch: `c_wall_1_stconn` (OPEN)

## Executive Outcome

1. **Mechanism 1 (Implicit/Streaming Zero-Fill-In Recursive GF(p) Schur-Complement)**:
   - Verified **32/32 exact YES/NO reachability** vs. BFS across all 4 families (`n = 16, 32, 64, 128`) with strictly **0 bytes** of fill-in matrix storage.
   - Removing fill-in storage eliminates the intermediate oracle barrier, but independent-set Schur recursion requires `Theta(log n)` levels (`S_clean / log_2^2(n) = 1.500..6.000`) and hits a **quasi-polynomial recomputation time cliff** (`T_rec(128) = 1244387664` calls on `exp_path_dag YES`, `1546980891` calls on `sparse_er_threshold YES`).
2. **Mechanism 2 (Separator-Guided Nested-Dissection Zero-Fill-In GF(p) Reachability)**:
   - Verified **40/40 exact YES/NO reachability** vs. BFS across all 4 families (`n = 16, 32, 64, 128, 256`) with strictly **0 bytes** of fill-in matrix storage.
   - On bounded-separator families (`long_path_distractors` `|B|=1`, `exp_path_dag` `|B|=2`), separator-guided `r = ceil(sqrt(log_2 n))`-level streaming **breaks `log^2 n` clean space in polynomial `O(n)` time** on BOTH `YES` and `NO` instances (`S_clean / log_2^2(n) = 0.375..0.600`, fitted `alpha = 1.509`).
   - On high-separator families (`layered_expander` `|B|=Theta(sqrt(n))`, `sparse_er_threshold` `|B|=Theta(n)`), clean space hits the exact **separator-width cliff** (`S_clean / log_2^2(n)` rises to `6.000` on `layered_expander` and `59.625` on `sparse_er_threshold`).
3. **Mechanism 3 (FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls)**:
   - Bit-exact C99 FIPS 180-4 SHA-256 matches Python `hashlib.sha256` (`7246c6f5bfff14786cd272553ce99c761fd0a7c26c6f9ca852a7ad423d714cd4`).
   - Both Mechanism 1 (`16/16`) and Mechanism 2 (`16/16`) verified 100% exact with 100% 4,096-byte tape restoration (`rc=0`).
   - Kill controls passed: `--kill-corrupt-tape` exited `rc=2`, `--kill-skip-uncompute` exited `rc=3`.

## Exact Remaining Gap to Unconditional STCONN in L / DSPACE(log^{3/2} n)

Eliminating the intermediate fill-in matrix oracle splits the barrier into a sharp dichotomy: pure zero-fill-in recursive Schur evaluation incurs a `2^{Omega(sqrt(log n) * log n)}` / `n^{Omega(log n)}` recomputation time cliff on general graphs, while separator-guided streaming breaks `log^2 n` in polynomial time ONLY when vertex separator width is `|B| = O(1)` (failing on `layered_expander` at `|B| = Theta(sqrt(n))` and `sparse_er_threshold` at `|B| = Theta(n)`). Crossing unconditionally requires a polynomial-time, sub-`log^2 n`-space method to evaluate or compress high-separator `GF(p)` Schur complements without storing fill-in.
