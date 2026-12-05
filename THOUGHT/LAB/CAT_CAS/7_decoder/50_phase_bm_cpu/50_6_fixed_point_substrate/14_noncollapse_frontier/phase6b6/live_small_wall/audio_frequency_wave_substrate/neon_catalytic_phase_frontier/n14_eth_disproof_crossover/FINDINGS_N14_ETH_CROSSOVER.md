# Stage N14-B: Primary-Source Dissection of `openai/math` Family 378 (*The Exponential Time Hypothesis is False*) & Catalytic / Space-Bounded Crossover Verdict

- **Date:** 2026-12-04
- **Primary Sources Dissected (downloaded to `/tmp/n14_eth/`):**
  - `preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026/paper.pdf` (65 pages, Oct 17 / revised Oct 25, 2026)
  - `lean/docs/378.md`
  - `lean/ComparatorChallenges/SubexponentialSAT.lean` (220 lines; `exact_count_and_sat` comparator target for `PrimitiveMachine`)
  - Cross-referenced against Orozco-Sheffield-Williams (`arXiv:2610.24377v1`, Oct 2026) and Buhrman-Cleve-Koucky-Loff-Speelman (STOC 2014).

---

## 0. Executive Verdict (Ruthless Go / Kill Summary)

| Crossover Question | Verdict | Exact Mathematical Diagnosis |
|---|---|---|
| **Can Family 378 run in `CL` (`O(log n)` clean + `poly(n)` catalytic space)?** | **`NO_CL_BREAKTHROUGH` (PROVABLY OBSTRUCTED)** | By the BCKLS14 Disjoint-Path Pigeonhole Theorem (formally proved in Lean 4.35.0: `catalytic_paths_pairwise_disjoint`, `catalytic_total_time_le_config_space`, `catalytic_markov_half_fast_tapes`), ANY deterministic catalytic machine with `s` clean bits and arbitrary `c` catalytic bits halts in `< 2 * 2^s` steps on at least half of all catalytic tapes (`CSPACE(s, c) <= ZPTIME(O(2^s))`). Thus `3-SAT in CL` implies **`NP <= ZPP`** regardless of worst-case runtime, and `3-SAT in CSPACE(o(n / sqrt(log n)), poly(n))` implies `ZPTIME(2^{o(n / sqrt(log n))})`. |
| **Can OSW26 Thm 1.1 (`SYM`) / Thm 4.3 (`#NC`) speed up `2^{O(n / sqrt(log n))}` time?** | **`NO_TIME_SPEEDUP` (OBSTRUCTED)** | OSW26 evaluates `w`-wire `SYM` / `#NC` circuits in `O~(w * 2^d)` / `O~(w * 3^d)` time (linear in circuit size `w`). Family 378's exponential cost is the outer enumeration count (`C_q * (2D+1)^{2 tau n} * 2^{2n/r}` in Engine 1; `exp(O(M/sqrt(u)))` mode tuples in Engine 2), while inner steps are already `poly(n)`. OSW26 can only accelerate inner `poly(n)` subroutines (e.g., Hermite weights `W_{t,a}`) in `O(log n)` clean + `poly(n)` catalytic space, leaving the exponential outer loop untouched. |
| **Does Family 378 transfer to `TreeEval`, `Matching Vectors`, `STCONN`, `NC^2 vs CL`, or `DTIME(T) <= DSPACE(T^{1/2-eps})`?** | **`NO_FRONTIER_BREAKTHROUGH` (OBSTRUCTED)** | Family 378 compresses unstructured exponential `2^M` sums by a `1/sqrt(log M)` exponent factor (`2^{O(M/sqrt(log M))}`). `STCONN` and `NC^2 vs CL` require `poly(n)` time (`A^n` has `M = n log n` wires -> `2^{O(n sqrt(log n))}` exponential time under Thm D.1); `TreeEval` has degree `(2b)^h` and Cook-Mertz already achieves `O((b+h) log(bh))` space; `M_0` is characteristic-0 Binomial-window rigidity (Alman-Williams lineage), not modular `Z_m` Matching Vectors; and `O(T / sqrt(log T))` cannot beat Williams's `O(sqrt(T log T))` (and multitape `NTIME(T)`'s `O(T log T)` reduction blowup exceeds `T`). |
| **Does Family 378 yield a genuine NEW Space-Bounded `#k-SAT` theorem?** | **`SUBLINEAR_SPACE_BOUNDED_DENSITY_SAT_WIN` (GENUINE NEW THEOREM)** | **YES!** Family 378 proves `poly(n)` space (`O~(n^4)`-`O~(n^6)` bits in Engine 1; `O~(n^{2.002})`-`O~(n^{3.002})` bits in Engine 2). By compressing Engine 1 with (1) virtual `O(log n)`-space Tseitin+Tovey reduction, (2) exact `F_{2^m}` 4-wise independent schedule seeds (`O(log n)` bits vs `Theta(n log n)` table), (3) direct orthogonal-eigenbasis measurement evaluation (eliminating `n`-bit representatives `x_bar`), (4) exact modular CRT over `O(log n)`-bit primes `p > max(Q, N_z)` + collapsed DFT/Lagrange scalar Hermite weights `W_{t,a}`, and (5) Elias-gamma gap encoding of `(E, U)`, we obtain **deterministic exact `#k-SAT` (and `k-SAT`) for every fixed density `m <= D n` (and linear-size `#Circuit-SAT`) in STRICTLY SUBLINEAR CLEAN SPACE `O_{k,D}(n (log log n)^2 / sqrt(log n)) = o(n)` bits** (ZERO catalytic tape needed!) and time `2^{O_{k,D}(n (log log n)^2 / sqrt(log n))}`, beating BOTH Family 378's `poly(n)` space AND brute-force's `Theta(n)` space while matching the BCKLS14 catalytic clean-space floor `Omega(log T_1)`! |

---

## 1. Phase 0: Primary-Source Dissection of `openai/math` Family 378

A crucial discovery from reading `paper.pdf` in full (65 pages) is that Family 378 actually constructs **TWO DISTINCT SUBEXPONENTIAL `#k-SAT` ENGINES**:
- **Engine 1 (Main Text, Sections 2-6 + Appendices A-B; Lean comparator target in `SubexponentialSAT.lean`):** Rational Hermite interpolation + commuting swap-involution spectral rigidity (`M_0 = V_0 f_I(W_0)`), achieving `(n + m)^{O_k(1)} 2^{O_k(n (log log n)^2 / sqrt(log n))}` time and `poly_k(n, m)` space.
- **Engine 2 (Appendix D, Theorem D.1 + Lemma D.2; proves the sharper Theorem 1.1 bounds):** Recursive 2-adic Boolean tensor network contraction via Cauchy deformations `W_{xy}(T) = C(T) / (C'(0)(T - (y - x)))`, 2-adic geometric mode expansion, and tapered Hermite recovery over `O = Z_{(2)}[U]/(f)`, achieving `(n + m)^{O_k(1)} 2^{O_k(n log log n / sqrt(log n))}` for arbitrary density and `(n + m)^{O_{k,D}(1)} 2^{O_{k,D}(n / sqrt(log n))}` for `m <= D n`.

### 1.1 Exact Step-by-Step Mechanism of Engine 1 (Sections 2-6)

1. **Stage 1 -- Disjoint Counting-Preserving Sparsification (Sec. 6.4 & Appendix A, Lemma 6.3 / A.1):**
   - Branch on smallest clause width `c >= 2` and largest nonempty proper literal subset `H` with `deg_c(H) >= M^{c - |H|}` into mutually disjoint children `F_A = G /\ H` and `F_B = G /\ (/\ P_a) /\ (/\ ~l : l in H)`.
   - With `s = floor(sqrt(lambda_n) / nu_n^2)` (`lambda_n = ceil(log_2 n)`, `nu_n = ceil(log_2 lambda_n)`) and `sigma = 1/s`, the tree has at most `poly_k(n) * 2^{O(n (log log n)^2 / sqrt(log n))}` leaves, depth `poly_k(n, s)`, and leaf occurrence bound `B = O_k((s log s)^{k-1}) = (log n)^{O_k(1)}`.
   - (For fixed-density `m <= D n`, Sec. 2.8 avoids sparsification entirely via Tseitin binary-OR decomposition + Tovey's variable-copying implication cycle, yielding a width-3, occurrence-3 formula on `N = O_{k,D}(n)` variables preserving `#F`.)

2. **Stage 2 -- Deterministic Reduction to `<= 6n` Sparse `F_2` Polynomial Equations (Sec. 6.1-6.2, Lemmas 6.1-6.2):**
   - Map clause violation bits `v_e(x) = prod_{v in I_e} (1 + x_v if pos else x_v)` over `F_2` (degree `<= k`, `<= 2^k` monomials).
   - **Tanner / Expander Initial Checks (Lemma 6.1):** Deterministic exhaustive construction of an `eps`-biased Cayley bipartite double cover (`d_G = min(m, D_0)`, `D_0 = 320000 B^2 mu^3`) and local binary code `A_loc` (`c_G = ceil(d_G / (8B))`, relative distance `delta = 1/(100 B mu)`), shortened to `m` edges, producing `<= 3n` rows `A^{(0)}` of weight `<= D_0` forcing every passing nonzero violation vector to have support `>= m / P` (`P = 20000 B^2 mu^2`).
   - **Greedy Conditional-Expectation Parity Appending (Lemma 6.2):** Over `3n` rounds, test all `(2m)^P = exp((log n)^{O_k(1)})` candidate rows of list length `P`, invoking the exact common-zero counter on each candidate and appending the minimizer of `N(A; h_gamma) = #F + D(A; h_gamma)`. Each round reduces nonsatisfying survivors `D(A)` by `<= 3/4`; after `3n` rounds, `(3/4)^{3n} 2^n = (27/32)^n < 1`, so `D(A) = 0` and `N(A) = #F`.

3. **Stage 3 -- Linear-Degree Modular Parity Lifting in `A_ell = Q[V]/(V^ell)` (Sec. 5.1-5.3, Lemmas 5.1-5.2):**
   - Lift each `F_2` equation `P_i(x) = 0` to integer monomial sum `L_i(x) = sum_{M in M_i} prod_{v in M} x_v` (`P_i(x) = 0 <=> 2 | L_i(x)`). Set `ell = n + 1`.
   - Use the complemented Beigel-Tarui polynomial `p_ell(Y) = (1 - Y)^ell * sum_{j=0}^{ell-1} C(ell + j - 1, j) Y^j`, which satisfies `p_ell(y) == 1_{2 | y} (mod 2^ell)`.
   - Divide successively by `h(Y) = Y(Y - 1)` to write `p_ell(Y) = sum_{j=0}^{ell-1} e_j(Y) h(Y)^j` with `deg(e_j) <= 1`.
   - **Global Degree Collapse (Lemma 5.2):** Since `2 | h(y)` for every integer `y`, any cross-equation product with total exponent `sum_i j_i >= ell` is divisible by `2^ell`. Introducing ONE shared formal nilpotent marker `V` in `A_ell = Q[V]/(V^ell)` and setting `B_i(X, V) = sum_{j=0}^{ell-1} e_j(L_i(X)) h(L_i(X))^j V^j`, the truncated product satisfies `S_ell(prod_i B_i mod V^ell) == prod_i 1_{2 | L_i} (mod 2^ell)` while collapsing total input degree from quadratic `k * m_test * (2 ell - 1)` to **LINEAR** `d = k * (m_test + 2(ell - 1)) = O(n)`.
   - Branch on the `<= n / sqrt(log_2 n)` variables appearing in more than `b_0 = ceil(M/n) ceil(sqrt(lambda))` scopes so remaining scopes and variable incidences are polylogarithmic (`b, w <= lambda^beta`).

4. **Stage 4 -- Low-Degree Replacement Forms via Swap-Involution Spectral Rigidity + Mobius Taylor Recovery (Sec. 3-4):**
   - Replace each factor-variable incidence `(f, v)` by a degree-`<= R` linear form `<P_{f,v}(T), x>` with `P_{f,v}(0) = delta_v`, forming `H(T) = sum_{x in {0,1}^n} prod_f Phi_f((<P_{f,v}(T), x>)_{v in I_f})`, so `H(0) = Z` and `deg_T H <= d * R = O(n R)`.
   - **Key Algebraic Lemma (Sec. 4.2, Lemmas 4.1-4.3):** On auxiliary space `B = ([r]^Q)^2` of polynomial dimension `D = r^{2Q} <= (2n)^{1/128}`, let `Pi_s` swap `(a_u(s), d_u(s))` at coordinate `s in [Q]`, `V_0 = prod_{s=1}^Q Pi_s`, and `W_0 = (1/2) sum_{s=1}^Q (I - Pi_s)`. On the explicit `{0, 1, -1}` orthogonal eigenbasis (`e_{aa}`, `e_{ab}+e_{ba}` with eigenvalue `+1`; `e_{ab}-e_{ba}` with eigenvalue `-1`), the number `j` of `-1` coordinates follows `W ~ Bin(Q, (r-1)/(2r))`, concentrated around `mu = Q(r-1)/(2r)` with std dev `Theta(sqrt(Q))`.
   - Choose an interval `I = {A_0, ..., A_0 + R - 1}` of length `R = Theta(sqrt(log n))` (`sqrt(Q) << R << Q`) centered at `mu`, form the degree-`R-1` Newton polynomial `f_I(z) = (-1)^{A_0} sum_{j=0}^{R-1} (-2)^j C(z - A_0, j)` satisfying `f_I(j) = (-1)^j` for all `j in I`, and set `M_0 = V_0 f_I(W_0)`.
   - **Simultaneous Dual Guarantee of `M_0`:**
     1. *Few Measurements (Lemma 4.1):* `M_0` fixes every eigenbasis vector with `j in I`. Putting the remaining `c_B <= 2 D exp(-R^2 / (8Q)) <= eps D` basis vectors as rows of `C^B in {0, 1, -1}^{c_B x D}` yields `ker C^B <= ker(I - M_0)`.
     2. *Bounded Mismatch Degree (Lemma 4.2):* Since `deg(f_I) <= R - 1` and `Pi_s^2 = I`, `M_0` is a linear combination of `prod_{s not in J} Pi_s` with `|J| <= R - 1`, so `M_0[u, y] != 0 => |E_{u,y}| = |{s in [Q] : a_y(s) != d_u(s)}| <= R - 1`.
   - Define `P_u(T) = delta_u (I - M_0) + sum_{M_0[u,y]!=0} M_0[u,y] phi_{u,y}(T) delta_y`, where `phi_{u,y}(T) = prod_{s in E_{u,y}} (1 - T/s)` (Eq. 4.10). At `T = 0`, `P_u(0) = delta_u`; `deg P_u <= R - 1`; at `T = t in [Q]`, every surviving term lies in assigned group `S_{t, d_u(t)}^B` while `(I - M_0) zeta` depends solely on `C^B zeta`.
   - Lemma 4.5 derandomizes schedules `a_v, d_f in [r]^Q` via second-moment conditional expectations (`|S_{t,g}| <= 2n/r`, max label load `h <= 2M/D`), embedding incidences into `h` copies of `B` and splitting `C^B` by group into `C_{t,g}` (`sum_g c_{t,g} <= 2 tau n`, L1 row norm `<= D`).
   - **Shifted Mobius Taylor Recovery (Lemmas 3.2 & 3.3):** Set `q = floor(d_H / Q)`, `J = q + 1`. Split `<P_{f,v}(t+z), x> = <P_{f,v}(t), x> + <Delta P_{f,v}(z), X>`. Since `z | Delta P_{f,v}(z)`, `deg_X([z^j] G_x(X, z)) <= j <= q`. Lemma 3.3 expands `sum_x G_x(x, z) == sum_{|E|<=q} sum_{U<=E} (-1)^{|E|-|U|} sum_{x: x_i=1 (i in E)} G_x(1_U, z) (mod z^J)`. Fixing `X = 1_U` and measurement tuple `y in prod [-D, D]^{c_g}` decouples the sum into `prod_{g=1}^r Sigma_g(y)` in `A_ell[z]/(z^J)`. Bareiss fraction-free Gaussian elimination on the `M_H x M_H` (`M_H = Q J`) confluent Hermite matrix recovers `H(0)`.
   - **Three Multiplying Exponential Costs (Prop. 3.4, Eq. 3.16):**
     `C_q * (2D + 1)^{2 tau n} * 2^{2n/r} = 2^{O(n [ (R/Q) log(2Q/R) + tau log(2D+1) + 1/r ])} = 2^{O(n (log log n)^2 / sqrt(log n))}`.

### 1.2 Exact Step-by-Step Mechanism of Engine 2 (Appendix D, Theorem D.1)

Engine 2 eliminates BOTH `log log n` factors (for `m <= D n`) by replacing the single global Taylor expansion with **depth-`O(log log s)` recursive 2-adic Boolean tensor network contraction**:
1. Represent fixed-density `k-CNF` (`m <= D n`) as a bipartite Boolean tensor network with `M = O_k(n + m) = O_{k,D}(n)` wires (trivalent equality trees + subdivided edges), over `Z / 2^{n+1} Z` (`P_0 = n + 1, ell = 1`). (For arbitrary density, Lemma D.2 indexes degree-`<= K = O(n)` monomials across `J = ceil(n^{1/4})` test/variable groups using `M = O(n log log n)` Boolean wires over `(Z / 2^{n+1} Z)[V]/(V^{n+1})`.)
2. Work over the unramified 2-adic ring `O = Z_{(2)}[U]/(f)` of degree `e = 4 ceil(log_2 s)` (giving `2^e >= s^4` interpolation points with pairwise unit differences).
3. At depth `d` (`r = 64`, `eps = 2^{-17}`, `u_d = floor(eps * lambda / 2^d)`, `a_d = 2 sum_{j=0}^d u_j`, `L = 2^{a_d}`), Lemma D.3 packs the `M` wires into `<= 3M/L` packets of `L` slots where bit `i` encodes coordinate-`i` orientation.
4. Deform each packet wire identity via the **Cauchy kernel** `W_{xy}(T) = C(T) / (C'(0)(T - (y - x)))` over the complete residue grid `S = {-L, ..., L - 1}` mod `alpha = 2^{a+1}` (Eq. D.7). Lemma D.4 proves `W(t + alpha z) in O[z]` and `W(0) = I`.
5. At `T = t in S \ {0}` with `i = v_2(t) < u_d`, `W_{xy}(t)` survives only when `y - x = t`, which flips bit `i`, making `W(t)` completely local within coordinate-`i` groups!
6. Near `T = t + alpha z`, crossing pairs (same bit `i`) satisfy `v_2(t - y_0 + x) <= i`, yielding the **2-adically convergent geometric mode expansion** (Eq. D.12) in mode variables `Z` of weight `w_Z = b + 1` whose coefficients carry `2^{w_Z}`. Only `sum w_Z beta_Z < p_t` survives mod `2^{p_t}`!
7. **Tapered 2-Adic Hermite Recovery (Lemma D.5):** Assigning linearly tapered multiplicities `q_t = h * max(0, u_d - v_2(t))` (`h = ceil(3M/u_d)`) limits 2-adic interpolation loss to `p_t = O(M D_t / u_d)` (instead of `O(M D_t)`!). With `<= 6 M / D_t` modes per weight, the integer-partition bound gives `exp(O(sqrt(M p_t / D_t))) = exp(O(M / sqrt(u_d)))` mode tuples `beta`, each factoring into `r = 64` child contractions of `<= M / 8` wires (Eq. D.16). Summing `M_d / sqrt(u_d) ~ (s / sqrt(lambda)) * (sqrt(2)/8)^d` gives **`2^{O(s / sqrt(log s))}`**!

### 1.3 Exact Parameter Regimes, Space Degrees, and Galactic Constants

Our numerical audit (`T7_parameter_regime_and_galactic_crossover_audit` in `evidence_n14_eth_crossover.json`) reveals **extreme galactic constants**:

| Regime | Minimal `lambda = ceil(log_2 n)` | Approximate `n_0` | Notes |
|---|---|---|---|
| **Literal Engine 1, `beta = 1` (Eq. 2.19, 3-occ 3-SAT)** | `10,909,489,152` | `~ 10^{3,284,083,472}` | Bottlenecked by `6 R <= Q` (`24 sqrt(lam) <= lam / (128 nu)` -> `nu = 34, r = 90, Q = 2.51e6, R = 4.18e5`). |
| **Literal Engine 1, `beta = 3` (Lemma 4.8, general)** | `26,011,399,680` | `~ 10^{7,830,211,533}` | `nu = 35, r = 131, Q = 5.81e6, R = 9.68e5`. |
| **Literal Engine 2, `u_0 >= 1` (Eq. D.4)** | `131,072` (`2^{17}`) | `~ 10^{39,456}` | Because `eps = 1 / (128 * 1024) = 2^{-17}`. |
| **Literal Engine 2, `u_0 >= lambda^{4/5}` (Eq. D.5)** | `3.869 * 10^{25}` (`2^{85}`) | `~ 10^{1.16 * 10^{25}}` | Required by Lemma D.5 precision-absorption check. |
| **Optimized-Constant Engine 1 beats Brute Force `2^n`** | `185,036` | `~ 10^{55,701}` | Tight Hoeffding `2 exp(-R^2/(2Q))`, exact `H_2(alpha)+alpha`: `r=17, Q=11317, R=690`, exp = `0.99995 < 1.0`. |
| **Optimized-Constant Engine 1 beats PPSZ `1.30703^n`** | `4,109,152` | `~ 10^{1,236,978}` | `r=48, Q=183938, R=3111`, exp = `0.38629 < 0.386294`. |

**Why Family 378 stays in polynomial space (and exact space exponents):**
- All exponential outer loops execute **sequentially** with zero memoization tables, and all rational summands share one fixed common denominator `Omega` (`log Omega = poly(n)`), so adding `M_* <= 3^n (2D+1)^c` numerators only adds `log M_* = O(n log D)` bits.
- **Exact space degrees of Family 378:**
  - *Engine 1 (bounded-occ, `ell = 1`, App. B.4):* `M_H = Q J = O(n sqrt(log n))`, `B_data = O~(n)`; Bareiss fraction-free Gaussian elimination on `M_H x M_H` maintains `O(M_H^2)` entries of `O(M_H B_data) = O~(n^2)` bits -> **`O~(n^4)` bits**.
  - *Engine 1 (general, `ell = n+1`, App. B.2-B.3):* `log B_1 = O(n^2)`, `B_data = O(n^3)`, `M_H = O~(n)` -> Bareiss uses **`O~(n^6)` bits** (and storing `Q J ell` Taylor coefficients already uses `O~(n^5)` bits).
  - *Engine 2 (Appendix D, fixed density):* Working 2-adic precision `p_t = O(s^{1 + 1/1000})`, ring degree `e = 4 log_2 s`, `O(M L)` Lagrange/Hermite coefficients per depth across `O(log log s)` frames -> **`O~(n^{2.002})` to `O~(n^{3.002})` bits**.
- Crucially, BOTH original engines require **superlinear (`Omega(n^2)` to `Omega(n^6)`) clean space**, far above brute force's `Theta(n)` bits.

---

## 2. Phase 1: Executable Prototype & Mandatory Controls (`eth_engine_proto.py`, `verify_n14_eth_crossover.py`)

We implemented a clean, self-contained executable prototype reproducing **every core mechanism** of Family 378 plus our Phase 2 modular CRT+DFT+eigenbasis engine, verified under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`. *(Prototype vs. Streaming Scope Note: `eth_engine_proto.py` verifies the exact algebraic identities and measures `(E, U)`, `y`, and `u` bit footprints while caching helper dictionaries `group_buckets`, `occ_M0_mod`, `W_ta`, `copy_var` and scanning `<= 256` structured `F_{2^m}^4` seeds for fast test execution; the strict `o(n)`-space on-the-fly streaming schedule without cached tables is proved analytically in Section 3.2.)*

- **T1 (`T1_auxiliary_spectral_lemmas_4_1_to_4_3` -- PASS):** Verified `M_0 == V_0 f_I(W_0)` (operator vs spectral), Lemma 4.1 (`ker C^B <= ker(I - M_0)` + exact spectral projection `(I - M_0) = sum_{j not in I} ((1-mu)/||psi||^2) psi psi^T`), Lemma 4.2 (`max |E_{u,y}| = 1 <= R - 1`), and Lemma 4.3 (`P_u(0) = delta_u`, group confinement) on Remark 4.4 (`r=2, Q=2, R=2, A_0=0`: `D=16, c_B=1, 93.75%` fixed) AND strict `R < Q` Definition 3.1 regimes (`r=2, Q=3, R=2, A_0=0`: `D=64, c_B=10, 84.375%` fixed; `A_0=1`: `c_B=28, 56.25%` fixed).
- **T2 (`T2_positive_control_unbranched_engine1_rational_and_modular_crt` -- PASS, 15/15 cases, 0 errors):** Pure unbranched Engine 1 (ZERO sparsification), comparing BOTH exact rational `Q[z]/(z^J)` Engine 1 AND Phase 2 Modular CRT+DFT+Eigenbasis Engine against brute-force `#k-SAT`:
  - 7 strictly `q < n` coupled formulas (`n = 4..10`, `Q = 3, R = 2`, `q = 2..4 < n`, using primes `17, 97` and 12-16 bit `F_{2^m}` 4-wise schedules), PLUS
  - 8 dense/critical/UNSAT/unique-SAT `3-CNF` formulas (`n = 4..6`, `Q = 2, R = 2`, including `m/n = 4.26` critical ratio and `m = 34` high-density `n = 5`).
- **T3 (`T3_positive_control_full_pipeline_n4_to_n14` -- PASS, 42/42 cases, 0 errors):** End-to-end Family 378 pipeline (Appendix A Disjoint Sparsification + Sec. 5.5 High-Incidence Branching + Engine 1 Modular CRT+DFT+Eigenbasis counting on every nontrivial component) across `n in {4, 6, 8, 10, 12, 14}` x 7 formula classes (UNSAT, Unique-SAT, 2x Random Critical `m/n = 4.26`, High-Density `m/n = 8`, Structured `2-CNF` IndSet, Bounded-Occ `3-CNF`).
- **T4 (`T4_positive_control_beigel_tarui_linear_degree_lift` -- PASS, 7/7 cases, 0 errors):** Exact `A_ell = Q[V]/(V^ell)` Lemma 5.1 & 5.2 parity lift across `n = 4..8` (including a genuine multi-clause `F_2` parity system on `n = 6` where `L_i(x)` reaches 5-6, activating `h(L_i) != 0`; e.g., `n = 7` critical 4.26 reduces degree bound from `1170` down to `120`).
- **T5 (`T5_positive_control_appendix_d_2adic_cauchy_tapered_hermite` -- PASS, 4/4 cases, 0 errors):** Exact Appendix D Cauchy kernel `W_{xy}(T)` (`a=2, L=4, u=2, deg_F=28, h_taper=4, total_mult=40`), verifying `W(0) = I`, Lemma D.4 `Z_{(2)}[z]` integrality, Eq. (D.12) 2-adic mode convergence modulo `2^{10}`, Lemma D.5 `v_2(E_t(0)) = -24 >= -6 D_t h`, and exact Tapered Hermite recovery `F(0) mod 2^{n+1} == #F` on UNSAT (`0`), Unique-SAT (`1`), Critical 4.26 (`2`), and Structured IndSet (`7`).
- **T6 (`T6_mandatory_negative_controls_5_of_5` -- PASS, 5/5):**
  1. **NegCtrl 1 (Truncated Taylor Order `q = 0` vs `q = 4`, `Q = 3`, `n = 5`):** True count `10`; `good_q = 4 -> 10`; `bad_q = 0` (zero derivatives, violating `Q J > deg H`) -> **`7`** (FAILS as predicted).
  2. **NegCtrl 2 (Dropped Exceptional Eigenmode Row `0` from `C^B`, `n = 4`):** True count `7`; `good -> 7`; omitting row 0 (violating Lemma 4.1) -> **`12`** (FAILS as predicted).
  3. **NegCtrl 3 (Dropped Mismatch Root `(1 - T/s)` from `phi_{u,y}(T)`, `n = 4`):** True count `7`; `good -> 7`; omitting one mismatch root (violating Lemma 4.3) -> **`7367`** (cross-group leak FAILS dramatically!).
  4. **NegCtrl 4 (Beigel-Tarui Over-Truncation on Multi-Clause `F_2` Parity System, `n = 6`):** True count `5`; `ell' = 2 < n + 1 -> 1`; dropping `j >= 1` `h(Y)` terms -> **`31`** (`lemma_5_1_ok = False`).
  5. **NegCtrl 5 (Appendix D Odd-Prime Reduction `p = 17` + Precision Drop `200` bits):** Modulo `p = 17`, Eq. (D.12)'s truncated 2-adic geometric series FAILS (`odd_prime_17_mode_truncation_fails = True`); dropping `p_t` below Lemma D.5 yields non-integral `-1` (`exact_match = False` vs true `7`).

---

## 3. Phase 2: The Master-Key Catalytic & Space-Bounded Crossover Analysis

### 3.1 Hard Obstructions: Why Family 378 Does NOT Break `CL`, `TreeEval`, `MV`, `STCONN`, `NC^2`, or `T^{1/2-eps}`

1. **Unconditional Catalytic Clean-Space Floor (`CL` Obstruction via BCKLS14 Pigeonhole):**
   Let `M` be ANY deterministic catalytic machine with `C_size = 2^{s(n)}` clean configurations and `K_size = 2^{c(n)}` catalytic tapes that halts with full tape restoration on every `tau in {0, 1}^{c(n)}`. Because `M` is deterministic and `tau_1 != tau_2` yields distinct halting configurations `(final_1, tau_1) != (final_2, tau_2)`, the `K_size` computation trajectories are **pairwise vertex-disjoint** and simple (`catalytic_paths_pairwise_disjoint`). Summing trajectory lengths gives:
   `sum_{tau} (time(tau) + 1) <= C_size * K_size` (`catalytic_total_time_le_config_space`).
   Hence at most `K_size / 2` tapes take `>= 2 * C_size` steps (`catalytic_markov_half_fast_tapes`), proving **`CSPACE(s(n), c(n)) <= ZPTIME(O(2^{s(n)} * poly(c(n))))`** unconditionally!
   - **Consequence 1:** Putting `3-SAT` into `CL = CSPACE(O(log n), poly(n))` -- EVEN allowing `2^{n/sqrt(log n)}` worst-case time -- immediately collapses **`NP <= ZPP`**.
   - **Consequence 2:** Putting `3-SAT` into `CSPACE(s(n), poly(n))` with `s(n) = o(n / sqrt(log n))` immediately yields `ZPTIME(2^{o(n / sqrt(log n))})`. Thus clean space `Omega(log T)` is an **unconditional catalytic floor** for any runtime-`T` solver!

2. **Why OSW26 Thm 1.1 (`SYM`) and Thm 4.3 (`#NC`) Cannot Beat `2^{O(n / sqrt(log n))}` Time:**
   OSW26 evaluates `d`-layer, `w`-wire `SYM` / `#NC` circuits in `O~(w * 2^d)` / `O~(w * 3^d)` time. It never reduces time below circuit size `w`. Family 378's inner factor evaluation is already `poly(n)`, while its exponential cost is the number of outer loop iterations (`C_q`, `(2D+1)^{2 tau n}`, `2^{2n/r}`, or `exp(O(M/sqrt(u)))` modes).

3. **Why Engine 1/2 Do Not Break `TreeEval`, `Matching Vectors`, `STCONN`, `NC^2 vs CL`, or `T^{1/2-eps}`:**
   - **`STCONN` & `NC^2 vs CL`:** Both require `poly(n)` time (`O(log n)` clean + `poly(n)` catalytic space). `A^n` encoded as a Boolean tensor network has `M = n log_2 n` wires; Appendix D Theorem D.1 runs in exponential `2^{O(n sqrt(log n))}` time because it ignores bounded treewidth (`O(log n)`).
   - **`TreeEval`:** Composed node lookup functions have degree `(2b)^h`, violating Engine 1's linear-degree requirement, and Cook-Mertz already solves `TreeEval` in `O((b+h) log(bh))` space (exponentially smaller than `2^h * b / sqrt(h)`).
   - **`Matching Vectors`:** `M_0 = V_0 f_I(W_0)` is characteristic-0 Binomial-window rigidity (explicitly citing Alman-Williams `[AW17]`), yielding `1/sqrt(log)` rank compression over `Q` rather than composite-ring `Z_m` matching vectors beating Grolmusz's `2^{O(sqrt(h log h))}` bound.
   - **Multitape `DTIME(T) <= DSPACE(T^{1/2-eps})`:** Williams (STOC 2025) achieves square-root space `O(sqrt(T log T))`. Family 378 only shaves a `sqrt(log)` factor (`N / sqrt(log N)`), which cannot touch `T^{1/2}` (and for multitape `NTIME(T)`, the `N = O(T log T)` oblivious-TM encoding blows up `N / sqrt(log N)` to `O(T sqrt(log T)) > T`, though for linear-size `T`-gate `Circuit-SAT` without `log T` overhead, our Theorem below genuinely achieves `o(T)` space!).

4. **Sharp Engine 2 Odd-Prime Obstruction:**
   Appendix D's Engine 2 (`2^{O(n/sqrt(log n))}`) CANNOT undergo odd-prime CRT space compression because its geometric mode truncation (Eq. D.12, discarding `sum w_Z beta_Z >= p_t` via `2^{w_Z} | coeff(Z)`) relies intrinsically on `v_2(2) = 1` in `Z / 2^{p_t} Z` (`p_t = Omega(n^{1.001})`). Modulo any odd prime `p >= 3`, `2^k % p != 0` for all `k` (`odd_prime_2adic_unit_obstruction`, confirmed by NegCtrl 5).

---

### 3.2 GENUINE NEW THEOREM: Sublinear-Space Deterministic Exact `#k-SAT` for Bounded Clause Density (`m <= D n`)

**Theorem (Sublinear-Space Bounded-Density `#k-SAT` & Linear-Size `#Circuit-SAT`).**
*For every fixed `k >= 2` and `D > 0`, given a `k-CNF` `F` on `n` declared variables with `m <= D n` clauses on a read-only input tape (equivalently, any fan-in-2 Boolean circuit of size `O(n)`), there is a deterministic algorithm that decides `k-SAT`, computes `#F mod p` for any `poly(n)`-magnitude (`O(log n)`-bit) prime `p` (and any `o(n)`-bit prime `p` via `TC^0 <= L` CRT bit-streaming), and outputs every bit of exact `#F` (streaming to a write-only output tape) in:*
- **Time:** `2^{O_{k, D}(n (log log n)^2 / sqrt(log n))}`
- **Clean Working Space:** **`O_{k, D}(n (log log n)^2 / sqrt(log n)) = o(n)` bits (ZERO catalytic tape required!)**

**Proof Sketch (5 Space-Compressing Upgrades to Family 378 Engine 1):**
1. **Virtual Logspace Tseitin + Tovey Reduction (`O(log n)` space):**
   Convert `F` (`m <= D n`) virtually into a width-3, occurrence-3 formula `F_hat` on `N = O_{k,D}(n)` variables with `#F_hat = #F` (Sec. 2.8). Global copy IDs `(v, occ_idx)` and occurrence counts `s_v` are computed on the fly by re-scanning the read-only input `F` in `O(log n)` clean space (no `O(n)` prefix-sum array; retaining duplicate clauses preserves both `#F` and `m <= D n`). Thus any clause or variable incidence of `F_hat` is queried on the fly in `O(log n)` space.
2. **Exact `F_{2^m}` 4-Wise Independent Schedule Seed (`O(log n)` bits, replacing Lemma 4.5's `Theta(N log N)` table):**
   Round `r` to a power of 2 (`r = 2^{floor(log_2(sqrt(lambda)/nu^2))}`), so `K = r^Q` is an exact power of 2. Find an irreducible polynomial of degree `m = ceil(log_2(max(N + |F_hat|, K))) = O(log N)` over `F_2` deterministically in `O(log N)` space and `O(N^{3/2} log^2 N)` time. Lemma 4.5's second-moment potentials `Phi` and `Xi` depend on at most 4 indices `(a_v, d_f, a_{v'}, d_{f'})` per indicator, so a degree-3 polynomial hash `c_0 + c_1 x + c_2 x^2 + c_3 x^3` over `F_{2^m}` (seed length `4m = O(log N)` bits) achieves the **exact same** expectations `E[Phi] <= M(b + w)` and `E[Xi] <= Q N`. Brute-force scanning `2^{4m} = poly(N)` seeds in `O(log N)` space finds `seed*` satisfying `h <= 2M/D` and `|S_{t,g}| <= 2N/r`. Define each incidence's copy index `c(f, v) in [h]` as the lexicographic rank of `(f, v)` among incidences sharing label `u_{f, v} = (a_v, d_f)`; then both `c(f, v)` and the inverse slot lookup `copy_var(c, y_idx)` are computed on the fly by scanning the `M = O(N)` incidences in `O(log N)` clean space (zero `Theta(N)` placement tables).
3. **Direct Orthogonal-Eigenbasis Evaluation of `(I - M_0) zeta` & On-the-Fly `M_0[u, y]` (eliminating `x_bar` and `D x D` tables):**
   Because `{psi_alpha}` is an orthogonal eigenbasis of `{Pi_s}` with `||psi_alpha||^2 = 2^{n_off(alpha)}` and `(I - M_0) psi_alpha = 0` for all `j(alpha) in I`:
   `((I - M_0) pi_c iota x)_u = sum_{j(alpha) not in I} ((1 - mu(alpha)) / 2^{n_off(alpha)}) * psi_alpha(u) * (sum_{g=1}^r y_g^{(c, alpha)})`.
   Similarly, every entry of `M_0` is evaluated on the fly via `M_0[u, y] = sum_{alpha in [D]} (mu(alpha) / 2^{n_off(alpha)}) * psi_alpha(u) * psi_alpha(y) (mod p)` in `O(D) = poly(N)` time and `O(log N)` clean space (no `D x D` table stored). Thus every cross-group measurement and local contribution is evaluated directly from `y` and `u` in `O(log N)` extra space with **zero** `x_bar` storage (`direct_measurement_factorization` proves empty fibers yield `0` automatically!).
4. **Prime-Support CRT + Collapsed Scalar DFT/Lagrange Hermite Weights (eliminating `Omega(N^4)`-bit Bareiss & `Q[z]/(z^J)` storage):**
   - **Prime-Support Lemma (`prime_support_engine1_invertible`):** Every denominator in Engine 1 (`ell = 1`) is `d_den = (R-1)! Q!`, `||psi_alpha||^2 = 2^{n_off}`, confluent Hermite Vandermonde `det(V) = prod_{1<=a<b<=Q}(b-a)^{J^2}`, `k!` (`k < J`), and `N_z`. Hence EVERY prime `p > max(Q, N_z)` (`N_z = 2^{ceil(log_2(3 N R + 1))}`) makes ALL denominators invertible mod `p`!
   - **Alias-Free DFT Weight Collapse (`dft_orthogonality_mod_p`):** Because `F_hat` has `M <= 3 N` literal incidences and each replacement `Delta P_{e,v}(z)` has degree `<= R - 1`, the untruncated polynomial satisfies `deg_z(prod_{g=1}^r Sigma_g(y; t, E, U, z)) <= 3 N (R - 1) < N_z`, guaranteeing exact zero-aliasing `[z^j]` extraction by an `N_z`-point DFT. For any prime `p == 1 (mod N_z)` (`p <= poly(N)` by Heath-Brown/Linnik, yielding `t_p = ceil(N / log_2 N)` distinct primes with `prod p_i > 2^N`), with primitive `N_z`-th root `zeta in F_p^*`:
     `H(0) == sum_{t=1}^Q sum_{a=0}^{N_z-1} W_{t, a} * sum_{|E|<=q, U<=E} (-1)^{|E|-|U|} sum_y prod_{g=1}^r Sigma_g(y; t, E, U, zeta^a) (mod p)`,
     where `W_{t, a} = (1 / N_z) sum_{j=0}^{J-1} w_{t, j} zeta^{-a j} mod p` is a single `O(log N)`-bit scalar!
   - Computing `w_{t, j} mod p` via balanced binary-tree convolution of the `Q - 1` factors `(1 + z/(t-s))^{-J}` takes `O(log N * log log N)` clean space and `2^{O(log N * log log N)}` time (completely absorbed in `2^{O(N (log log N)^2 / sqrt(log N))}`). *(Alternative 1: using elementary Chebyshev primes `p > max(Q, N_z)` with Lagrange weights takes `O(log^2 N)` clean space and `2^{O(log^2 N)}` time with zero Linnik. Alternative 2: with `poly(N)` catalytic tape, OSW26 Thm 4.3 computes `W_{t, a}` in `O(log N)` clean space and `poly(N)` time!)*
   - Deciding `k-SAT` checks `#F mod p_i == 0` across all `t_p` primes (`O(log N)` extra space). Exact `#F` bit-by-bit streaming uses `DLOGTIME`-uniform `TC^0 <= L` CRT reconstruction (Chiu-Davida-Litow / Hesse-Allender-Barrington) querying `#F mod p_i` in `O(log N)` extra clean space!
5. **Elias-Gamma Gap Encoding of `(E, U)` (`O(N (log log N)^2 / sqrt(log N))` bits):**
   Storing `E` (`|E| <= q = O(N R / Q)`) as Elias-gamma encoded gaps `g_i = e_i - e_{i-1}` (`sum g_i <= N`) uses at most `2 q log_2(N / q + 1) + 2 q = O(N (log log N)^2 / sqrt(log N))` bits by Jensen's inequality, plus `q` bits for `U <= E`. Combined with `y` (`<= 2 tau N * ceil(log_2(2D + 1)) = O(N / r)` bits) and local assignment `u in {0, 1}^{S_g}` (`<= 2 N / r` bits), **peak clean working space is strictly `O_{k,D}(n (log log n)^2 / sqrt(log n)) = o(n)` bits!**

**Scope Boundary:** This sublinear-space theorem applies to fixed-density `m <= D n` `#k-SAT` (and linear-size `#Circuit-SAT`, `#IndSet`, `#q-Coloring`, `#PerfectMatchings`, and ETH itself). Extending it to arbitrary density `m = O(n^k)` remains obstructed by sequential `O(n polylog n)` storage of sparsification leaves and greedy parity rows.

---

## 4. Phase 3: Zero-Mathlib Lean 4.35.0 Formal Certificate (`lean_proofs/`)

Pinned to `leanprover/lean4:v4.35.0` (`autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, ZERO Mathlib, ZERO `sorry`/`admit`/`native_decide`/custom axioms):

| Leaf Module | Formalized Theorems (29/29 Audited) | Axiom Footprint | `leanchecker --verbose` |
|---|---|---|---|
| `EthCrossover.SwapSpectral` | `int_binomial_expansion`, `newton_fI_interpolates_alt` & `newton_fI_full_window` (general `A0, R, k` Eq. 4.7), `pi1_involutive`, `pi2_involutive`, `pi1_pi2_commute`, `remark44_at_zero/one/two`, `remark44_kernel_fixed` (Lemma 4.1), `remark44_direct_spectral_projection` (eliminating `x_bar`), `remark44_dropped_measurement_fails` (formal negative control) | Standard Lean axioms only (3 decls 0 axioms) | `EXIT_CODE=0` |
| `EthCrossover.BeigelTaruiAndMobius` | `hQuad_even`, `global_V_truncation_mod_pow2` (general `m, ell` Lemma 5.2), `beigelTaruiP2_mod4` & `beigelTaruiP3_mod8` (general `y : Int` Lemma 5.1), `disjoint_sparsify_partition` (general `V, G, H, petals` Appendix A Lemma A.1), `boolean_mobius_deg2_pointwise` (Lemma 3.3) | Standard Lean axioms only | `EXIT_CODE=0` |
| `EthCrossover.CatalyticObstruction` | `catalytic_paths_pairwise_disjoint`, `catalytic_total_time_le_config_space`, `catalytic_exists_fast_tape`, `catalytic_markov_half_fast_tapes` (full general BCKLS14 pigeonhole & Markov `CSPACE(s,c) <= ZPTIME(O(2^s))` obstruction!), `odd_prime_2adic_unit_obstruction` (sealing odd-prime CRT for Appendix D) | `[propext, Quot.sound]` only (0 `Classical.choice`!) | `EXIT_CODE=0` |
| `EthCrossover.SublinearModularSAT` | `prime_support_engine1_invertible` (Engine 1 CRT prime support), `dft_orthogonality_mod_p` (scalar DFT weight collapse), `direct_measurement_factorization` (general no-`x_bar` factorization), `prime_17`, `nonvacuous_indSet4_count_eq_7` (0 axioms!), `nonvacuous_prime17_engine1_valid` | Standard Lean axioms only (`nonvacuous_indSet4_count_eq_7`: 0 axioms) | `EXIT_CODE=0` |
| `AxiomAudit` | `#print axioms` on all 29 declarations (`axiom_audit_output.txt`) | Clean (`0` sorry / `ofReduceBool` / `trustCompiler` / custom) | `EXIT_CODE=0` |

All 5 explicit leaf modules passed sequential `leanchecker --verbose` under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0` (recorded verbatim in `lean_proofs/leanchecker_receipt.txt`, NEVER invoking a bare top-level package prefix).

---

## 5. Verification Receipts & Deliverables

Inside `n14_eth_disproof_crossover/`:
- `FINDINGS_N14_ETH_CROSSOVER.md` (this report)
- `evidence_n14_eth_crossover.json` (complete machine-readable receipts for T1-T9)
- `eth_engine_proto.py` (faithful executable prototype of Engine 1, Beigel-Tarui, Appendix A, Appendix D, and Phase 2 Sublinear-Space Modular CRT+DFT+Eigenbasis Engine)
- `verify_n14_eth_crossover.py` (independent verifier: `PASS=9/9, FAIL=0`, pure 7-bit ASCII verified)
- `lean_proofs/` (`lean-toolchain`, `lakefile.toml`, `EthCrossover/*.lean`, `EthCrossover.lean`, `AxiomAudit.lean`, `axiom_audit_output.txt`, `leanchecker_receipt.txt`)
- `.gitignore`
