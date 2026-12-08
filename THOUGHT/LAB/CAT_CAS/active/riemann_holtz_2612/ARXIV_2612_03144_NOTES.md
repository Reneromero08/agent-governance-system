# Source Digest: Olga Holtz, "The Riemann Hypothesis for humans" (`arXiv:2612.03144v1`)

- **arXiv ID:** `arXiv:2612.03144v1` (`math.NT`), posted `2026-12-02` (dated `2026-11-30`)
- **Author:** Olga Holtz (University of California, Berkeley)
- **URL:** `https://arxiv.org/abs/2612.03144` (PDF: `https://arxiv.org/pdf/2612.03144`)
- **Downloaded PDF SHA-256:** `cc52385651353778acc526edd33bfad1943b1b43c2a19d4a2696fbf4c81eccc0`
- **FRAME:** exploration
- **CARRIER:** catalytic_tape

---

## 1. Core Definitions (Section 1)

- Modulus `Q = 18480 = 2^5 * 3 * 5 * 7 * 11`, with `phi(Q) = 3840`.
- A prime `d` is **admissible** if `d == 9239 (mod 18480)`. The smallest admissible primes are `d = 9239, 46199, 64679, 138599, 230999, 267959`. Notice `-d == 1 (mod 8)` and `-d == 1 (mod p)` for every odd prime `p | Q`, so every prime dividing `Q` splits in `Q(sqrt(-d))`.
- Quadratic character `chi_d(a) = (a / d)` (Legendre symbol), von Mangoldt weight `w(a) = Lambda(a) * (1 - chi_d(a))`.
- Centered weighted inert-prime sum (`Eq. (1)`):
  `R_d(y) = sum_{a <= y, a == 1 (mod Q)} w(a) * (1/a - 1/y) - (log y)/phi(Q) - c_d`, with `lim_{y->inf} R_d(y) = 0` and `R_l(y) <<_{d,A} (log(2y))^{-A}` (`Eq. (3)`).

---

## 2. Logical Chain of Theorems & Lemmas

1. **`Theorem 1.1` (Fourth-power criterion, Sec. 1 & 3):**
   If for every `eps > 0` and admissible `d` (or a set `D_eps` with `Z^{1-o(1)}` primes in `(Z, 2Z]`),
   `sum_{j <= T} 4 j^3 R_d(j^4) <= C_{d,eps} T^{2+eps}` (`Eq. (2)`),
   then RH holds (`Re(rho) = 1/2` for every nontrivial zero of `zeta(s)`).
2. **`Lemma 2.1` (Fourth-power Mellin quadrature, Sec. 2):**
   With `M(s) = integral_1^inf R_d(y) y^{-s} dy` (`Re(s) > 1`), the difference
   `M(s) - sum_{j >= 1} 4 j^{3-4s} R_d(j^4)`
   extends holomorphically to `Re(s) > 1/2` because `Var_{[J,2J]} f_s' << J^{2 - 4 Re(s)}` converges over dyadic blocks for `Re(s) > 1/2`. Hence sampling at `y = j^4` preserves every pole in `Re(s) > 1/2`.
3. **`Lemma 3.1` (Heath-Brown quadratic large-sieve twist selection, Sec. 3):**
   For any fixed proposed off-line zero `rho` (`1/2 < beta = Re(rho) < 1`), there exists `delta > 0` such that all but `O_rho(Z^{1-delta})` admissible primes `d in (Z, 2Z]` satisfy `L(s, psi * chi_d) != 0` on `{rho} U [beta, 1]` for all `psi mod Q`. Proven via a Mobius-mollified Dirichlet polynomial `P_d(s)` (coefficients `<= U` vanish identically) bounded in L2 by Heath-Brown's quadratic large sieve (`[3]`).
4. **Landau Negative-Residue Proof of `Theorem 1.1` (Sec. 3):**
   By `Eq. (4)`, `M(s)` has a pole at `rho` with untwisted zeros contributing with the same sign and chosen twists contributing zero poles. Setting `B(y) = sum_{j^4 <= y} 4 j^3 R_d(j^4)` and `g(y) = C y^theta - B(y) >= 0` (`theta = (2+eps)/4 < beta`), Landau's theorem forces a real singularity `v in [beta, 1)` with simple pole residue `-N / (phi * v^2 * (1 - v)) < 0`, contradicting `g >= 0`.
5. **`Lemma 4.1` (Removal of auxiliary cutoff `X`, Sec. 4):**
   For `q` supported on primes of `Q`, `Phi = (Z/qZ)^x`, `A_0 = |Phi_a| = f/phi(Q)`, `B_0 = |Phi_b|`, `a = x*b`, and cutoff weights `kappa_tau = b` on `Phi_b` and `a/X` elsewhere, the normalized excess `u_x = r_x / (a B_0)` satisfies `u_x = R_Q(x) - R_Q(X) + (A_0/B_0) R_1(X) = R_d(x) + O_{d,alpha}(x^{-2})`.
6. **`Proposition 5.1` (Basis-invariant adelic volume comparison, Sec. 5):**
   For `n` independent source columns `Y` spanning `W`, terminal matrices `X_xi`, exterior wedges `w_xi = wedge^n X_xi`, adelic height `H(W) = 2 av_{sigma|inf} log ||sigma w_1|| + 2 sum_p av_{nu|p} t_{nu,1}` (`Eq. (7)`, invariant under `Y -> Y C` by the product formula), and relative finite-place pairing `G(W)` (`Eq. (8)`), `G(W) <= H(W)/n + K_inf`.
7. **`Corollary 5.2` / Estimate `(A)` (External arithmetic bound, Sec. 5):**
   If the signed finite-place sum `sum_{j0 <= j <= T} 4 j^3 * R_{n_x} / (n_x m a B_0) <= C_{d,alpha} T^{2+20*alpha}` (`Eq. (A)`) holds at `x = j^4`, then `Theorem 1.1` yields RH. Holtz explicitly states that proving `(A)` is outside the scope of the 6-page note (proven externally in Alpoge `[1]` and Sernau `[6]`).

---

## 3. Paper Bibliography Reference Map

- `[1]` L. Alpoge (with Claude), *Announcement of a proof of the Riemann hypothesis and Dirichlet GRH, with accompanying Lean formalization*, 20 Nov 2026, `https://alpo.ge/remark.pdf`
- `[2]` E. Bombieri & W. Gubler, *Heights in Diophantine Geometry*, Cambridge Univ. Press, 2006, Sec. 1.3
- `[3]` D. R. Heath-Brown, *A mean value estimate for real character sums*, Acta Arith. 72 (1995), 235-275, Cor. 2
- `[4]` H. L. Montgomery & R. C. Vaughan, *Multiplicative Number Theory I*, Cambridge Univ. Press, 2007
- `[5]` M. O. Rubinstein, *An outline of the shortened proof of the Riemann Hypothesis*, v1.5.7, 29 Nov 2026 (`rh-outline.pdf`)
- `[6]` L. Sernau et al., *GRH for Dirichlet L-functions in Lean 4*, `https://github.com/lsernau/grh-lean` commit `72fead102f663d5c7a407964a13dc0cf9d977207`
