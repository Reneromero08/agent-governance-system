# Q42: Nonlocal CHSH Bell Violation Protection Scaling with Redundancy Df (P-012)

## Hypothesis

When entangled Bell pairs are protected by distance-d error-correcting codes
with correctable-error redundancy `Df = t = floor((d - 1) / 2)` (`DF-QEC-01`)
under physical noise rate `p` (`NABLA_S-QEC-02`), logical error is suppressed
exponentially in `Df` (`p_L ~ C(2*Df+1, Df+1) * (2*p/3)^(Df+1)` in the low-noise
regime, matching per-layer suppression `sigma^Df`), extending the critical noise
threshold `p_crit(Df)` at which nonlocal CHSH Bell violation (`S > 2`) survives
strictly monotonically with `Df`. Under identical encoding and decoding
circuits, classically correlated separable mixtures and decohered product states
never exceed the Bell bound `S <= 2`, confirming that redundancy protects
genuine quantum nonlocality without fabricating Bell violations.

## Claims

### C1: Monotonic Protection of CHSH Bell Violation and Low-Noise Suppression Scaling

Across code redundancy depths `Df = t in {0, 1, 2, 3}` (distance `d = 2*Df + 1`
in `{1, 3, 5, 7}` exact majority-vote/CSS logical channels, cross-checked via
exact density-matrix simulation of the `[[5,1,3]]` (`d=3, Df=1`) and `[[9,1,3]]`
Shor (`d=3, Df=1`) Bell-pair channels under i.i.d. single-qubit depolarizing
noise `p = NABLA_S-QEC-02`): (a) in the low-noise regime `p in [0.005, 0.05]`,
per-`Df` log-log slopes match `Df + 1` and combinatoric-offset-adjusted pooled
OLS matches unit slope against `(Df + 1) * log(p)`; (b) the critical noise
threshold `p_crit(Df)` where `CHSH(p) > 2.0` increases strictly monotonically
with `Df`, with `p_crit(3) >= 1.5 * p_crit(0)`; and (c) at `p = 0.05`, encoded
`CHSH(Df >= 1)` strictly exceeds unprotected `CHSH(Df = 0)` and remains `> 2.65`
(including on exact `[[5,1,3]]` and `[[9,1,3]]` Shor Bell channels).
**Falsifier:** C1: for low-noise physical error p in [0.005, 0.05] across Df in {0, 1, 2, 3}, per-Df OLS log(p_L) vs log(p) has R2 >= 0.999 and slope within 5 percent of (Df + 1) for every Df, AND combinatoric-offset-adjusted pooled OLS (removing log(C(2*Df+1, Df+1)*(2/3)^(Df+1))) vs (Df + 1)*log(p) has R2 >= 0.999 and slope in [0.98, 1.02]; critical CHSH threshold p_crit(Df) where CHSH(p) > 2.0 increases strictly monotonically (p_crit(0) < p_crit(1) < p_crit(2) < p_crit(3)) with p_crit(3) >= 1.5 * p_crit(0); at p = 0.05, encoded CHSH(Df >= 1) exceeds unprotected CHSH(Df = 0) and remains > 2.65 (cross-checked on exact [[5,1,3]] and [[9,1,3]] Shor Bell channels showing CHSH > 2.65 at p = 0.05 and strictly higher CHSH than unprotected Bell pairs). Failing any condition falsifies C1.

### C2: Strict Separation from Classical Separable and Decohered Controls

Under the exact same physical noise, encoding, and decoding channels across all
`Df in {0, 1, 2, 3}` and all tested noise rates `p >= 0`, both a classically
correlated separable Bell mixture `rho_sep = 0.5*(|00><00| + |11><11|)` and a
decohered product state `|00><00|` obey the exact Horodecki/Bell bound
`max CHSH <= 2.0` (within numerical tolerance `1e-9`).
**Falsifier:** C2: under identical noise and decoding circuits, both the classically correlated separable mixture 0.5*(|00><00| + |11><11|) and decohered product-state control satisfy max CHSH <= 2.0 + 1e-9 across all Df in {0, 1, 2, 3} and all p >= 0. Exceeding 2.0 + 1e-9 on any condition falsifies C2.

## Measurement specification

1. Exact CHSH observable and Horodecki maximum (PINNED):
   For any 2-qubit logical density matrix `rho` (4x4 Hermitian PSD, trace 1):
   Compute both `S_canon` and exact Horodecki `S_max = 2 * sqrt(u_1 + u_2)`
   where `u_1 >= u_2 >= u_3` are eigenvalues of `T^T @ T` with
   `T_{ij} = Tr(rho (sigma_i kron sigma_j))`.

2. Encoded Bell-pair logical channels across `Df = t in {0, 1, 2, 3}` (PINNED):
   - Primary parametric orthogonal X/Z CSS majority-vote family (`Df = t in {0,1,2,3}`,
     `d = 2*t + 1` in `{1,3,5,7}`): physical depolarizing noise `p` gives
     marginal X/Z flip rate `q = 2*p/3`, logical flip rate
     `p_L(p, t) = sum_{k=t+1}^{2t+1} C(2t+1, k) q^k (1 - q)^(2t+1-k)`, and
     Bell correlation tensor `T_xx = (1 - 2*p_L)`, `T_zz = (1 - 2*p_L)`,
     `T_yy = -(1 - 2*p_L)^2`.
   - Exact quantum code cross-checks (zero Monte Carlo error):
     (a) `[[5,1,3]]` (`d=3, Df=1`): exact enumeration over all `4^5 = 1024`
     Pauli error strings + exact syndrome recovery on `|Phi+>`.
     (b) `[[9,1,3]]` Shor (`d=3, Df=1`): exact factorized 3-block-of-3
     bit+phase syndrome recovery channel on `|Phi+>`.
     Cross-check both against direct full density-matrix syndrome projection
     at `p = 0.05`.

3. Statistics for C1 (PINNED):
   - Low-noise scaling on 10 log-spaced `p in [0.005, 0.05]` across `Df in {0,1,2,3}`:
     (i) per-`Df` OLS `log(p_L(p, Df))` vs `log(p)` compared to `Df + 1`;
     (ii) combinatoric-offset-adjusted pooled OLS of
     `log(p_L(p, Df)) - log(C(2*Df+1, Df+1) * (2/3)^(Df+1))` vs `(Df + 1) * log(p)`
     (also report raw unadjusted pooled OLS as a diagnostic).
   - Bisect `p_crit(Df)` where `CHSH(p, Df) = 2.0` to precision `1e-9` for
     `Df in {0, 1, 2, 3}`, `[[5,1,3]]`, and `[[9,1,3]]`.
   - Fixed sub-threshold check at `p = 0.05`: exact `CHSH`, `R-QEC-02` nines
     `-log10(max(p_L, 1e-16))`, and `SIGMA-QEC-01 = (p_L(p, Df) / p_L(p, 0))^(1/Df)`.

4. Controls for C2 (PINNED):
   Pass `rho_sep = 0.5*(|00><00| + |11><11|)` and `rho_prod = |00><00|` through
   the identical channels across all `Df in {0, 1, 2, 3}`, `[[5,1,3]]`,
   `[[9,1,3]]`, and `p in {0.0, 0.005, 0.01, 0.05, 0.10, 0.20}`; record exact
   Horodecki `S_max` and `S_canon`.

## FormalGen interface plan

Candidate canonical wire labels from `FORMALGEN/cli.py wires`:
- Entry object `qec_redundancy_input`:
  - `participation_ratio` (`DF-QEC-01`, unit `rank`, domain `[1.0, 16.0]`,
    strictly containing `q07_multiscale.composed_multiscale_state` `[2.0, 16.0]`)
  - `coherence_sigma` (`SIGMA-QEC-01`, unit `dimensionless`, domain
    `[0.00390625, 1.0]`, matching `q07_multiscale`)
- Exit object `chsh_protection_state`:
  - `restoration_fidelity` (`1 - p_L`, unit `dimensionless`, domain `[0.0, 1.0]`)
  - `entropy_gradient` (`p = NABLA_S-QEC-02`, unit `dimensionless`, domain
    `[0.001, 0.5]`)

Composition target: directly downstream of `q07_multiscale` on
`(participation_ratio, coherence_sigma)`, forming the 3-step chain
`q25_sigma -> q07_multiscale -> q42_bell`.
Provenance rule: exact combinatoric/Horodecki bounds may be tagged `"derived"`;
parametric CSS-to-`sigma^Df` asymptotic correspondence must be tagged `"assumed"`.

## Data and dependencies

- Self-generated exact quantum channels and matrix calculations.
- Python packages (`.venv-linux/bin/python`): `numpy`, `scipy`.
- Runtime class: CPU, < 10 seconds with single-thread BLAS.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q42_bell
