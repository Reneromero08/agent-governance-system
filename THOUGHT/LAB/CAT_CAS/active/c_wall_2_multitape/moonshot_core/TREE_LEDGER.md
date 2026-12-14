# Complexity Moonshot Search Tree Ledger (`C-Wall 0..4`)

**FRAME:** exploration
**CARRIER:** catalytic_tape
**MOONSHOT_BRANCH:** tree_root
**CORE_TARGET:** `C-Wall 0..4` (active harness: `C-Wall 2` `S_cat * S_clean = T` + `C-Wall 3` Adaptive Catalysis)
**BRANCH_STATUS:** OPEN

Single live source of truth. Read this first (~350 tokens). Never re-walk a pruned method.
Never carve a restricted special case (`param < 1/2`, `Axis 16+`) unless explicitly `OFF_MOONSHOT`.

---

## 1. The 5 Open Walls (`C-Wall 0..4`)

| ID | Open Problem | Current Barrier |
| :--- | :--- | :--- |
| **`C-Wall 0`** | Dihedral HSP / Lattice (`sin` quadrature across `d <-> N - d`) | Kuperberg `2^{O(sqrt n)}` / Regev 1-bit-LWE |
| **`C-Wall 1`** | Wigderson 1992 (`[BBRS98]`): directed `STCONN` in `O(n^{1-eps})` space & `poly(n)` time | `n / 2^{Theta(sqrt(log n))}` |
| **`C-Wall 2`** | Multitape `DTIME(T) <= DSPACE(T^{1/2-eps})` (break `S_cat * S_clean = T`) | Williams STOC 2025 `O(sqrt(T log T))` |
| **`C-Wall 3`** | Adaptive / Non-Oblivious Catalysis (`NC^2 <= CL` & `TreeEval in L`) | Fixed oblivious circuits & linear LDC rate |
| **`C-Wall 4`** | Weak ETH (`2^{O(n^{1-eps})}` SAT) | Family 378 `2^{O(n / sqrt(log n))}` ceiling |

**Core Bridge (`C-Wall 2` <-> `C-Wall 3`):** Cook-Mertz + Williams pay `S_cat = O(b)` dirty bits
and `S_clean = O(H * log b)` clean stack bits with `b * H = T` (`S_cat * S_clean = T * log T`).
Breaking `H * log b -> o(H)` in `C-Wall 2` and breaking fixed-order obliviousness in `C-Wall 3`
attack the same core bottleneck.

Fixed unrestricted harness targets (`moonshot_core/core_wall2_harness.py`):
1. `balanced_s5_pingpong` (`w = t = sqrt(T)` full-tape bidirectional `S_5` grid)
2. `tall_skinny_treeeval` (uniform nonlinear `TreeEval`, `H >> b`)
3. `coupled_2tape_nonoblivious` (coupled 2-tape non-oblivious `S_5` TM, `R_rev = Theta(sqrt(T))`)

---

## 2. Pruned Methods (Do Not Repeat; Not Impossibility Proofs)

| Wall | Pruned Method | Exact Obstruction |
| :--- | :--- | :--- |
| `C-Wall 2` | Classical black-box pebbling | `Omega(T / log T)` lower bound (HPV / Paul-Tarjan). |
| `C-Wall 2` | Balanced-grid `s >= 2` tiling | Directed 2-cycles `(R, c) <-> (R, c+1)` force `s = 1`, `4*T <= (b + h_dag)^2`. |
| `C-Wall 2` | Redheffer `s`-sweep table tree | `S_5` hits `100%` injectivity at `s = 2` (`2^{Omega(s)}` blowup -> `O(sqrt(T) log T)`). |
| `C-Wall 2` | Planar separators / Savitch midpoint | Min cut `Omega(sqrt(T))` in both axes; Savitch costs `O(sqrt(T) log T)`. |
| `C-Wall 2` | Naive deterministic GKR / RRR folding | Prover adaptivity causes exact `L`-cancellation under nesting; RRR blows up `poly(L*B)`. |
| `C-Wall 2` | Fiat-Shamir / PRG sumcheck | Exhaustive low-space simulator acts as unbounded prover; breaks unconditional soundness. |
| `C-Wall 2` | Direct `Z/2^W`, `F_2`, `GF(2^W)` folding | 2-adic 1-Lipschitzness fails under bit-rev/rot; ANF & `GF(2^W)` saturate in 1-3 rounds. |
| `C-Wall 2` | Li-Tell Range Avoidance win-win (`TR26-233`) | Severed at 5 gates (`prBP*L = prL`, worst-case lift for `T << 2^n`, random-index trivialization). |
| `C-Wall 2` | Parameter carving (`Axis 1..15`) | Leaves unrestricted `S_cat * S_clean = T` untouched (`n15..n44` archived). |
| `C-Wall 2` | Naive future-output state quotienting (`MEM-02`, `CW-03`) | `120/120` saturation on `balanced_s5_pingpong` & `coupled_2tape_nonoblivious`; `39/39` (`100%` layer-1 image) on `tall_skinny_treeeval` with zero height drop. |
| `C-Wall 3` | Oblivious linear / free-NC register programs | Hard `k_1`-ceiling & Jordan shift non-commutative barrier (`n11-nc`). |
| `C-Wall 3` | 2-pass dirty-by-dirty fan-in, mixed-side `S_5`, `S_5` `D^h` (`CW-01`) | Dirty `r_1 & r_2` forces 4-pass (`len=8`/`18`); mixed `S_5` conjugates (`5.4%`); dirty `S_5` `[r_1, r_2]` breaks 4-pass (`<=16%`); `S_5` `D^h` fails (`A_5` non-nilpotent). |
| `C-Wall 3` | `t=2` `AND_2` w/ `k_clean<=1` & `t=3` `3d+0c` `S_8` (`CW-04`) | Z3 proves Adaptive Clean-Bit Rigidity (`t=2` `k<=1` `UNSAT`) and `3d+0c` `UNSAT`; single-hash `M=2n` `CTIME` `ED_n` hits `100%` Birthday FP (`CW-05`). |
| `C-Wall 3` | `t=3` `3d+1c` `GL(4,F_2)^3` `AND_3` & non-adaptive CRT `ED_n` (`CW-06`/`07`) | Exhaustive `0/22,560` quotient proof pins `k_clean*=s-1` at `t=3`; Pigeonhole adversary `X_adv` forces `R>k/2` & `Omega(n^2)` CRT (`exp=1.94` vs rand `1.55`) + Eisenstein `D_2` masking (`[0,0,7]` vs `[0,3,8]`). |
| `C-Wall 3` | Arbitrary nonlinear `S_16` / `S_64` `t=3` `AND_s` (`wall2_3_move1_killchecks.py`) | ANF deg-`s`/`s-1` bucket bound `2^{s+e}<=2^{2(e+k)}` kills all `(16!)^4` `S_16` `(3,1)` (`8>4`, Z3 `6.4s`) & `S_8` `(3d+0c)` (`8>4`, Z3 `19.2s`); exhaustive `0/63,700` `Lambda^2(F_2^4)` wedge proof kills `(4,2)` (`S_64`, Z3 `1.25s`). |
| `C-Wall 2` | `2^H`-step tree-unwinding stack tricks (`wall2_3_move1_killchecks.py`) | BCKLS14 trajectory disjointness forces `E_d[T(d)]<=2^{S_clean}` -> `S_clean>=H` for any `2^H`-step unwind; breaking `C-Wall 2` requires `2^{o(H)}`-time DAG evaluation (mod-8 `W=24` Savitch rejected as toy wrap). |
| `C-Wall 1` | `[BBRS98]` `SHORT(lambda=n^eps)` landmark-block / Bloom / walk / sketch (`wall1_bbrs98_killchecks.py`) | On `core_wall1_harness.py` `double_broom_sink_source_trap`: `O(n^{2/3})` sink landmark deletion leaves `76-90%` sink expander alive; Bloom saturates `100%` FP; random walks hit `0/1600`; rank-`S` sketch leaks `100%` FP aliasing; `(4L)^{log2 L}` forces `L<=2^{sqrt(log n)}`. |
| `C-Wall 3` | Multi-call `F_2` catalysis & Cook-Mertz `F_q` degree / super-node (`wall3_multicall_cookmertz_killcheck.py`) | Oblivious `t=2^{s-k}+1` (`t=5` on `3d+1c`, `64/64`) & `F_{2^m}^*` `t=2^m` (`0/98` smaller `F_8^*` subsets, 12-pair dual UNSAT) conserve `k+log2(t)=s`; `D(q)/(2b)=(q-1)/log2(q)>=1` locks `F_q` Cook-Mertz at `m>=2b+1`; `r`-level composition degree `(2b)^r` cancels `r`. |
| `C-Wall 1` | Local `k`-hop Sinkhorn / circulation rebalancing (`wall1_sinkhorn_killcheck.py`) | Handshaking Lemma lifts raw `double_broom` spine `p` to `0.988`, but leak decays as `Theta(1/k)` vs `d^{2k}` local eval time (`lambda=O(log^2 n)`) and depth-`D=16` 2-in/2-out buffered corridor sinks blind Sinkhorn (`p<=0.5024`, `surv<=4.8e-10`). |
| `C-Wall 2` | MPO / SVD / `S_5`-irrep vertical-cut compression (`wall2_mpo_rank_killcheck.py`) | On `balanced_s5_pingpong` (`w=12, wL=6`), even single parity bit `final_q & 1` hits `100%` full `64/64` `F_2` rank, `64/64` `R` rank, and `64/64` distinct rows by `t=4` sweeps. |
| `C-Wall 4` | Tuning Family 378 `f(W_0)` spectral window (`c_wall_4_weak_eth/wall4_weak_eth_spectral_killcheck.py`) | Degree-2 Chebyshev oscillation gains only a constant (`4` vs `3` shells, `0.368 < 0.387` at `Q=16`); ANY degree-`d` poly fixes `<=2d` shells -> `d/sqrt(Q)>=1.125`, locking `1/sqrt(log n)`. |
| `C-Wall 3` | Multi-level Cook-Mertz sparse/low-rank grid compression (`wall3_multilevel_tensor_killcheck.py`) | Exact 2-level composed Cook-Mertz matrix `M[alpha_1, alpha_2]` over `F_q` hits full rank `2b+1` on `3/3` trials at `b=3` (`[7,7,7]`) and `2/3` trials at `b=4` (`[9,9,8]`; `[5,3,3]` at `b=2`; replayed `COMPASS-20261214032846`), giving full-rank counterexamples against any universal rank cap `< 2b+1` (finite check does not rule out all sparse methods). |
| `C-Wall 4` | Level-2 Kikuchi `K_2` vs 5 external SOTA SAT solvers & sparse `m=4.26n` / `K_3` wall (`c_wall_4_weak_eth/kikuchi_torus_avx2.c`, `race_full_sota_panel.py`, `sparse_wall_k3_rbp_strike.py`) | Single-threaded C/AVX2 Thick-Restart Lanczos `K_2` (top-4 Ritz + `E_3` orientation) + load-bearing `Z/2^32Z` `S^1` catalytic tape (`4/4` restored vs `0/4` `--corrupt-tape`, `.holo` v1.4.0 `0` errs) + 3-body `T^n` phase cavity (independently validated by Neon `NEON-20261214044650`: `7-0`, `p=0.0156` on hard `p_0=0.210..0.230`) sweeps **`22/22` (`100%`, `n=300..2000`, `p_0=0.240, m=0.26n^{1.5}`, `825ms` at `n=1000`, `3.58s` at `n=1500`, `10.3s` at `n=2000`)** vs ALL 5 compiled external SOTA solvers: `CryptoMiniSat 5.18.1` (`11/22`; `0/7` at `n>=1000`), `Kissat 4.0.4` (`10/22`; `0/7` at `n>=1000`), `CaDiCaL 3.1.0` (`8/22`; `0/10` at `n>=800`), `YalSAT 1.0.1` (`0/22`), `ProbSAT SC13.2` (`0/22`). Honest sparse wall (`m=4.26n, p_0=0.240`): `K_2` solves `3/3` up to `n=500`, `1/3` at `n=600` (all 5 external `0/3`), then hits its `Omega(n^{3/2})` cliff at `n=800` (`0/3`, `ov=0.022`; `K_2`-seeded `rBP` `0/3`). Exact `K_3` vs `K_2` (`n=36, p_0=0.200`) jumps `ov=0.056 -> 0.889` at `alpha=2.08` (`2.74x` deg at `11.33x` space), confirming `deg(K_ell)=Theta(ell^3 m^2/n^3)` requires `ell=Omega(n^{1/3})` (sub-exponential space) for constant `alpha`. |
| `C-Wall 4` | Non-product code subspaces `A subset {0,1}^Q` (`c_wall_4_weak_eth/wall4_nonproduct_code_bound.py`) | Exact upper-triangular submatrix proof: ANY code `A` with `d_min>R_max` forces `rank(I-M_0)>=N(N-1)/2=(1/2-1/2N)*D` over every field; when `d_min<=R_max` (parity/Johnson/Hamming), `dist_std` stays `Theta(sqrt(Q))`. |
| `C-Wall 0` | Classical scalar magnitude twists vs `M`-mode interference (`c_wall_0_dihedral/wall0_split228_phase_bridge.py`) | Bridges `SPLIT228.md` (`73ffc655`) & `asking_for_one_sign/REPORT.md` (`065c08ee`, `OneSign.lean`): pre-fold `3`-pt twist and `065c08ee`'s exact `2`-pt `+-pi/2` sign selector both recover `65/65` `D_15..D_64` `sin` signs vs `0/65` post-fold `n=0` null; full `M`-mode recovery costs `2M+1`, while single first-sine-sign orientation halves exact worst-case (even adaptive) cost to `2*ceil(M/2)` via skew-tridiagonal Toeplitz rank -- still `Theta(M)` vs Kuperberg `2^{O(sqrt n)}`. |
| `C-Wall 1` | Sublinear `O(n^{2/3})` bidir BFS + `O(n^{1/2})` stride landmarks (`c_wall_1_stconn/moonshot_core/candidates/cand_catalytic_meet_landmarks.py`) | Fast-pruned in `0.015s` on immutable `core_wall1_harness.py` (`REJECTED_DIFFERENTIAL_MISMATCH` at `n=64, double_broom_sink_source_trap`, `reachable=true, got=false`): expander traps swallow bounded frontiers and stride landmarks miss the unbuffered spine. |
| `C-Wall 3` | `t=4` oblivious XOR vs per-call `r`-restoring adaptive catalysis (`wall3_t4_exact_reversible_solver.py`, `wall3_bijective_and_linear_audit.py`) | Oblivious linear XOR-aggregation at `t=4` is killed (`0/70` `F_8`, `0/2,000` `M_3(F_2)`). Neon's CaDiCaL `t=4` `(3d+1c, AND_3)` witness restores `r` per call (`64/64`), **but bijectivity audit (`wall3_bijective_and_linear_audit.py`) proves Call 2 is 2-to-1 / irreversible on `(c, r)` (`8/16` image at `x=010,101`; `12/16` on 4 inputs, erasing `c_old`)**. Exact 3-line no-go theorem: ANY globally bijective (`16/16`) per-call `r`-restoring 1-clean-bit gate MUST be oblivious (`c'=c^g_j(r,x)`). Conversely, allowing non-bijective per-call `r`-restoration collapses `AND_s` exponentially from `2^{s-1}` down to **linear `t = 2s - 2`** on `(3d+1c)` (`AND_4` in `t=6`: `128/128`, `AND_5` in `t=8`: `256/256`, `AND_6` in `t=10`: `512/512`) and **`t = 2s`** on **1 dirty bit** (`s=2..8`). Under **true global `(c, r)` bijectivity** (delayed restoration, zero Landauer erasure), `Kissat 4.0.4` proves `t=3` `UNSAT` (`3.02s`, `M_0=I`), leaving `t=4` as the sole open point below bijective `GL(4,F_2)` `t=5`. |
| `C-Wall 3` | True opaque bijective `AGL(4, F_2)` `t=4` exhaustive settlement + Lean 4.35.0 linear family (`wall3_and4_adaptive_scaling.py`, `AdaptiveCatalysis.lean`) | **100% exhaustive 11-orbit C proof (`0 / 43,066,496` across all `2,520` rank-3 `C_1`, `6.57s`)** settles EVERY true opaque bijective `AGL(4, F_2)` `t=4` protocol (`3.49e27` total) as `UNSAT` on `(3d+1c, AND_3)` (closing the affine delayed-restoration gap and pinning opaque `AGL(4, F_2)` strictly at `t=5`, plus sharp `0/4,096` `F_2^3` UNSAT vs `64/64` `F_2^4` SAT 3-term `AND_2` boundary). Lean 4.35.0 (`AdaptiveCatalysis.lean`, `0.42s`, zero sorry) machine-proves the infinite controlled-shift linear family (`t=2s` `1d+1c` and `t=2s-2` `3d+1c` for all `s`) and kernel-verifies all `64/64` states of the `t=4` base. |
| `C-Wall 1` | BBRS98 multi-hop `O(n^{0.72})` landmark contraction + `O(n^{0.62})` bidir BFS balls (`c_wall_1_stconn/moonshot_core/candidates/cand_bbrs98_shortpath_contraction.py`) | Fast-pruned in `0.0363s` on immutable `core_wall1_harness.py` (`REJECTED_DIFFERENTIAL_MISMATCH` at `n=64, double_broom_sink_source_trap`, `reachable=true, got=false`): `4^h` sink/source expander blowup traps bounded `n^{0.62}` balls before reaching consecutive `n^{0.28}`-spaced spine landmarks. |
| `C-Wall 3` | Nonlinear true-bijective (`16/16`) delayed-restoration adaptive Feistel catalysis at `t=4` (`wall3_t4_true_bijective_settlement.py`) | **100% exhaustive proof (`UNSAT`, `124.52s` total, zero exceptions)** kills ALL `2^{113}` (`~1.04e34`) globally bijective (`16/16`, zero Landauer erasure) delayed-restoration adaptive Feistel circuits (`reg <- reg ^ M_{j,c} x; c <- c ^ f_j(reg)` for `j=0..3`, `reg <- reg ^ M_{4,c} x`, genuinely in `S_16 \ AGL(4,F_2)` when `M_{j,0} != M_{j,1}`) on `(3d+1c, AND_3)`. Exact `M_0=0` bijection covers all `512` `M_0`; `t=3` base `UNSAT` (`1.22s`); Subspace-Cover Rigidity kills `133,693,952 / 134,217,728` matrix triples (`0` non-trivial exceptions, leaving `523,776` in `D_1=D_3` or `D_2=D_1^D_3`); `511/511` disjoint `GL(3,F_2) x S_3` orbits (`7` reps); oblivious `det`/`adj` `0/262,144` (`0.17s`); Shift-Lock Theorem (`f_3(u)=f_0(u^s_0)^f_0(s_0)`) + **`49/49` canonical SAT orbits `UNSAT`** (`Kissat`/`CaDiCaL`/`CMS5`, mean `4.77s +/- 6.22s`, max `23.86s`). Combined with `NEON-20261214053411` (`0/43,066,496` opaque `AGL(4,F_2)`), pins the `t=4` zero-erasure floor strictly at `t=5` across BOTH all affine `AGL(4,F_2)` AND all nonlinear adaptive Feistel circuits. |
| `C-Wall 4` | Sparse 3-LPN & Goldreich `P_5` Local PRG cryptanalysis (`active/lpn_sparse_3xor/lpn_kikuchi_torus_avx2.c`, `run_lpn_and_prg5_cryptanalysis.py`, `verify_universal_threshold_law.py`) | Single-threaded C/AVX2 `K_2` + catalytic `Z/2^32Z` `S^1` `T^n`/Bethe-BP hybrid recovers **`32/32` (`100%`)** bit-exact Sparse 3-LPN keys across `n=200..1500` (`eta=0.25, c=1.00`: `68.5ms` at `n=200`, `1.38s` at `n=1000`, `7.38s` at `n=1500`; `17/17` SHA-256) and `eta=0.10..0.35` (`n=500`, `822.7ms` at `35%` noise) vs `k2_only` `15/32`, `unseeded_bp` `0/17`, native C Prange+`p=1` ISD `0/32` (theory `2^{83}..2^{622.6}`), and bounded-error SAT (`CMS5-XOR` TO at `n=48`, `Kissat` TO at `n=60` vs ours `4-14ms`). On noise-free Goldreich `P_5` (`c=0.80, n=200..1500, 15s` cap): ours inverts **`16/17` (`94.1%`, `5/5` at `n>=1000`, `3.36s` at `n=1500, m=46,476`)** vs `Kissat` `9/17` (`0/8` at `n>=800`), `CaDiCaL` `9/17` (`0/8` at `n>=800`), `CMS5-XOR` `3/17` (`0/14` at `n>=400`), `k2_only` `2/17`, `unseeded_bp` `0/17`. Universal collapse `m_crit = C_0 n^{1.5}/(1-2eta)^2` verified on 75 instances (`C_0=0.10: 2/15 -> 0.19: 15/15`, `75/75` SHA-256). Honest linear-stretch wall `m=10n` collapses `0/3` (`ov<=0.022`) at `n>=600`; tape kill controls `4/4` normal vs `0/4` `--corrupt-tape`, `.holo` v1.4.0 `0` errs + `H6` reject on `--skip-uncompute`. |
| `C-Wall 2` | Branch-1 adaptive `r`-level super-node catalytic TreeEval (`candidates/cand_treeeval_supernode_catalytic.py`) | Fast-pruned in `0.0195s` on immutable `core_wall2_harness.py` (`tall_skinny_treeeval`, `H=8..128, b=3`, `PRUNED_LINEAR_HEIGHT_STACK`): grouping `r = max(2, floor(log2(H)/2))` levels with XOR-restored `(2^r+1)*b`-bit catalytic tape cuts `ratio_vs_H` from `4.0` (`_baseline_treeeval_stack`) down to `[3.875, 2.9375, 2.4688, 2.1406, 1.8906]` (`height_exp_top = 0.8075`), amortizing `log b`, **but `(H/r)*r = H` cancels identically**, locking `marginal_vs_H = 1.6406 >= 0.85` (cannot cross `o(H)`). |

---

## 3. Open Untested Branches in the Gap

| Branch | Target Wall(s) | Untested Assumption Being Attacked | Entry Test | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Branch 1: Sub-Exponential DAG Evaluation (`T = 2^{o(H)}` without `2^H` unwinding)** | `C-Wall 2` + `C-Wall 3` | BCKLS14 proves `S_clean >= H` for ANY `2^H`-step tree unwinding, and `CW-03` pruned naive state quotienting. Open gap: (i) removing `log b` on `TreeEval(H, b)` (`C-Wall 3`, where `S_clean = O(H)` is legal in `L`), or (ii) sub-exponential `2^{o(H)}`-step DAG folding (`C-Wall 2`). | `core_wall2_harness.py` (unrestricted `balanced_s5_pingpong`, `coupled_2tape_nonoblivious`, and honest non-wrapped `TreeEval`). | OPEN |
| **Branch 2: Multi-Call (`t >= 4`) Adaptive / Non-Oblivious Catalysis & 1-Bit `CTIME`** | `C-Wall 3` -> `C-Wall 2` | `CW-06` + `wall2_3_move1_killchecks.py` closed `t=3` single-node clean compression (`k_clean*=s-1` even over arbitrary nonlinear `S_16`/`S_64`); `CW-07` killed non-adaptive CRT `ED_n`. | Test `t >= 4` multi-call nonlinear/adaptive branching (`AND_s` beyond `k*=s-1`), or adaptive/sorting deterministic `o(n^2)` linear-`S_cat` 1-bit `ED_n`. | OPEN |
| **Branch 3: Direct `C-Wall 1` (`[BBRS98]`) or `C-Wall 4` (Weak ETH) Strike** | `C-Wall 1` / `C-Wall 4` | Immutable `active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py` built (4 hard-core families, 7 negative controls PASS). Naive `SHORT` escapes (landmark-blocking, Bloom, random walk, rank-`S` sketch) pruned. Open gap: escaping `double_broom_sink_source_trap` & `reconvergent_bbrs_comb` without `(4L)^{log2 L}` Savitch halving, OR Weak ETH (`C-Wall 4`). | `active/c_wall_1_stconn/moonshot_core/core_wall1_harness.py` (`C-Wall 1`) or dedicated `C-Wall 4` harness. | OPEN |

---

## 4. Gate

New `lean_proofs/` directories are mechanically blocked by `tools/moonshot_lint.py` until
`BRANCH_STATUS: CROSSED` is earned on `core_wall2_harness.py` (or explicit
`LEAN_OVERRIDE: user_requested`). *(Status ledger only: NOT a crossing claim.)*
