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

---

## 3. Open Untested Branches in the Gap

| Branch | Target Wall(s) | Untested Assumption Being Attacked | Entry Test | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Branch 1: Catalytic Call-Stack Compression (`H -> o(H)`)** | `C-Wall 2` + `C-Wall 3` | Cook-Mertz reuses dirty bits for values (`b`) but holds `H * log b` clean stack bits (`alpha_1..alpha_H`). Naive state quotienting pruned (`CW-03`); no `Omega(H)` lower bound is known for tall-skinny `TreeEval` (`H >> b`). | `tall_skinny_treeeval`: nested/higher-order catalytic stack reuse or pointerless reversible recursion. | OPEN |
| **Branch 2: Nonlinear / Batched / Non-Abelian / Adaptive Catalytic LDCs** | `C-Wall 3` -> `C-Wall 2` | Known LDCs (`Z_6` matching vectors) are linear, pointwise, non-adaptive. `CW-01` proved read-only multilinear shears AND same-side `S_5` relays run in linear `4d` (vs Barrington `4^d`), and adaptive `D^h` finds `h_zero` in `log2(N)` probes on nonlinear `GF(2)` tables; dirty-by-dirty fan-in remains the cliff. | `compass_wall_bridge/cw01`: combine `4d` same-side `S_5`/multilinear relays + adaptive `D^h` into a concrete query separation beating linear `h_lin(s)` or `O(H log b)`. | OPEN |
| **Branch 3: Direct `C-Wall 1` (`[BBRS98]`) or `C-Wall 4` (Weak ETH) Strike** | `C-Wall 1` / `C-Wall 4` | `[BBRS98]` stalls at `2^{sqrt(log n)}` via oblivious Savitch/Wigderson hops; Family 378 stalls at `1 / sqrt(log n)` via disjoint sparsification. | Build dedicated `< 200`-line immutable core oracle first if pivoting here. | OPEN |

---

## 4. Gate

New `lean_proofs/` directories are mechanically blocked by `tools/moonshot_lint.py` until
`BRANCH_STATUS: CROSSED` is earned on `core_wall2_harness.py` (or explicit
`LEAN_OVERRIDE: user_requested`). *(Status ledger only: NOT a crossing claim.)*
